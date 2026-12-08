"""Model-free imports, worker configuration and helper behaviour."""
import struct
import subprocess
import sys

import pytest

from tools.splendorust_batched_eval_20261205 import common as c
from tools.splendorust_batched_eval_20261205 import worker as w


def test_imports_load_no_tensor_framework_or_gpu_runtime():
    code = ("import sys\n"
            "import tools.splendorust_batched_eval_20261205.control\n"
            "import tools.splendorust_batched_eval_20261205.worker\n"
            "import tools.splendorust_batched_eval_20261205.analysis\n"
            "bad = [m for m in ('torch', 'torch_directml', 'numpy') if m in sys.modules]\n"
            "print(bad)\n"
            "sys.exit(1 if bad else 0)\n")
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=c.ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def config(mode, **extra):
    base = dict(schema="batched_eval_worker_config_v1", mode=mode, folder="outputs/x",
                panel=dict(path="p.json", bytes=1, sha256="a" * 64))
    cpus = {"cpu_single": [0], "split": [0], "dml": list(range(12)), "dml_repeat": list(range(12)),
            "cpu_lane": [4]}[mode]
    base.update(cpus=cpus, **extra)
    return base


def test_worker_config_pins_are_predeclared():
    assert w.validate_config(config("cpu_single"))
    assert w.validate_config(config("split"))
    assert w.validate_config(config("cpu_lane", lane=2, go="outputs/go.json"))
    assert w.validate_config(config("dml", cpu_reference=dict(path="r.f32", bytes=1, sha256="b" * 64)))
    with pytest.raises(c.StudyError):
        w.validate_config(dict(config("cpu_single"), cpus=[2]))
    with pytest.raises(c.StudyError):
        w.validate_config(config("cpu_lane", lane=1, go="outputs/go.json"))      # lane 1 is CPU 2, not 4
    with pytest.raises(c.StudyError):
        w.validate_config(config("dml"))                                         # missing CPU reference
    with pytest.raises(c.StudyError):
        w.validate_config(dict(config("cpu_single"), mode="train"))


def test_round_orders_alternate():
    assert w.round_orders((1, 2, 8), 3) == [[1, 2, 8], [8, 2, 1], [1, 2, 8]]


def test_timed_loop_counts_and_cycles():
    seen = []
    latencies = w.timed_loop(seen.append, ["a", "b", "c"], 2, 4, 0.0)
    assert seen == ["a", "b", "a", "b", "c", "a"] and len(latencies) == 4
    assert all(type(x) is int and x >= 0 for x in latencies)


def test_timed_loop_meets_both_floors_and_restores_gc():
    import gc
    ticks = iter(range(0, 10**9, 1000))          # every clock read advances 1 microsecond
    seen, gc_during = [], []
    call = lambda x: (seen.append(x), gc_during.append(gc.isenabled()))
    latencies = w.timed_loop(call, ["a"], 0, 3, 0.0001, clock=lambda: next(ticks))
    assert len(latencies) > 3 and not any(gc_during) and gc.isenabled()     # 100 us floor needs ~50 batches
    assert all(x == 1000 for x in latencies)
    ticks = iter(range(0, 10**12, 10**9))        # every read advances 1 s: the count floor binds
    assert len(w.timed_loop(lambda x: None, ["a"], 0, 5, 0.5, clock=lambda: next(ticks))) == 5
    with pytest.raises(ZeroDivisionError):
        w.timed_loop(lambda x: 1 / 0, ["a"], 0, 2, 0.0)
    assert gc.isenabled()


def test_dml_repeat_config():
    alpha = dict(path="a.f32", bytes=1, sha256="c" * 64)
    good = config("dml_repeat", cells=[dict(implementation="compiled", batch=512, alpha_outputs=alpha)])
    assert w.validate_config(good)
    for cells in ([], [dict(implementation="compiled", batch=100, alpha_outputs=alpha)],
                  [dict(implementation="compiled", batch=512, alpha_outputs=alpha)] * 2,
                  [dict(implementation="compiled", batch=512)]):
        with pytest.raises(c.StudyError):
            w.validate_config(config("dml_repeat", cells=cells))


def test_unpack_rows_roundtrip():
    values = [float(i % 13) for i in range(c.PANEL_ROWS * c.OUTPUTS)]
    rows = w.unpack_rows(struct.pack("<" + "f" * len(values), *values))
    assert len(rows) == c.PANEL_ROWS and rows[1][0] == values[c.OUTPUTS]
    with pytest.raises(c.StudyError):
        w.unpack_rows(b"\0" * 8)


def test_predeclared_design_constants():
    assert c.CPU_BATCHES == (1, 2, 8) and c.DML_BATCHES == (8, 32, 64, 128, 256, 512)
    assert c.GO_RATIO == 5.0 and c.PARK_RATIO == 2.0 and c.REFERENCE_LANE_BATCH == 1
    assert c.LANE_CPUS == (0, 2, 4, 6) and all(c.PANEL_ROWS % b == 0 for b in c.CPU_BATCHES + c.DML_BATCHES)
    assert [b for b, _ in c.LANE_WINDOWS].count(1) == 2


def test_publish_json_is_atomic_and_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "OUT", tmp_path / "outputs" / "study")
    item = c.publish_json(c.OUT / "go.json", {"start_unix": 1.5})
    assert c.read_bound(item) == {"start_unix": 1.5} and not (c.OUT / "go.json.tmp").exists()
    with pytest.raises(c.StudyError):
        c.publish_json(c.OUT / "go.json", {"start_unix": 2.0})


def test_wait_for_go_retries_until_parseable(tmp_path, monkeypatch):
    path = tmp_path / "go.json"
    path.write_bytes(b'{"schema":"batched_eval_lane_go_v1","start_')          # torn write
    calls = []
    real_sleep = w.time.sleep

    def fake_sleep(seconds):
        calls.append(seconds)
        path.write_bytes(b'{"schema":"batched_eval_lane_go_v1","start_unix":12.5}')
        real_sleep(0)

    monkeypatch.setattr(w.time, "sleep", fake_sleep)
    assert w.wait_for_go(path, limit=5)["start_unix"] == 12.5 and calls
    path.write_bytes(b'{"schema":"other","start_unix":1}')
    with pytest.raises(c.StudyError):
        w.wait_for_go(path, limit=5)


def test_quiet_verdict():
    from tools.splendorust_batched_eval_20261205 import control
    calm = [dict(pid=1, name="explorer.exe", cpu_percent=9.0), dict(pid=2, name="python.exe", cpu_percent=0.5),
            dict(pid=3, name="python.exe", cpu_percent=50.0)]
    assert control.quiet_verdict(5.0, calm, own_pid=3)["passed"]
    assert not control.quiet_verdict(20.0, calm, own_pid=3)["passed"]
    assert not control.quiet_verdict(5.0, calm, own_pid=99)["passed"]                  # another busy Python
    native = calm + [dict(pid=4, name="Diagnostic_Bridge.exe", cpu_percent=0.0)]
    assert control.quiet_verdict(5.0, native, own_pid=3)["native_search_processes"]
    assert not control.quiet_verdict(float("nan"), calm, own_pid=3)["passed"]


def test_stderr_fallback_scan_and_repeat_cells(tmp_path, monkeypatch):
    from tools.splendorust_batched_eval_20261205 import control
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "OUT", tmp_path / "outputs" / "study")
    folder = c.OUT / "dml"
    folder.mkdir(parents=True)
    assert control.stderr_fallbacks(folder) == []
    (folder / "stderr.log").write_bytes(b"loading\nThe operator aten::foo is not currently supported on the DML "
                                        b"backend and will fall back to run on the CPU\nok\n")
    assert len(control.stderr_fallbacks(folder)) == 1
    alpha = dict(path="a.f32", bytes=1, sha256="c" * 64)
    result = dict(cells=[dict(implementation="compiled", batch=8, valid=True, invariant=True, alpha_outputs=alpha),
                         dict(implementation="compiled", batch=32, valid=False, invariant=True, alpha_outputs=alpha),
                         dict(implementation="eager", batch=8, valid=True, invariant=False, alpha_outputs=alpha),
                         dict(implementation="eager", batch=32, rejection="unsupported_operation")])
    assert control.repeat_cells(result, []) == [dict(implementation="compiled", batch=8, alpha_outputs=alpha)]
    assert control.repeat_cells(result, ["op will fall back to the CPU"]) == []


def test_graph_ir_comparison_ignores_only_type_name_counters():
    from tools.splendorust_batched_eval_20261205 import runtime
    accepted = b"graph(%self.1 : __torch__.Net.___torch_mangle_194.Net,\n  %x : Float(1, 31, 48))\n"
    fresh = b"graph(%self.1 : __torch__.Net.___torch_mangle_3.Net,\n  %x : Float(1, 31, 48))\n"
    result = runtime.compare_graph_ir(fresh, accepted)
    assert result["normalized_equal"] and not result["raw_equal"]
    assert result["normalized_sha256"] == result["accepted_normalized_sha256"]
    other = b"graph(%self.1 : __torch__.Net.___torch_mangle_3.Net,\n  %x : Float(2, 31, 48))\n"
    assert not runtime.compare_graph_ir(other, accepted)["normalized_equal"]


def test_accepted_r2_graph_ir_is_bound():
    raw = c.read_bytes_bound(c.R2_GRAPH_IR)
    assert b"___torch_mangle_194" in raw
    from tools.splendorust_batched_eval_20261205 import runtime
    assert "___torch_mangle" not in runtime.normalized_graph_ir(raw)


def test_fallback_warnings_are_distinct_with_counts():
    import warnings
    from tools.splendorust_batched_eval_20261205 import runtime
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        for _ in range(1000):
            warnings.warn("benign per-call note", UserWarning)
        warnings.warn("operator aten::foo will fall back to run on the CPU", UserWarning)
    items, fallbacks = runtime.fallback_warnings(captured)
    assert [x["count"] for x in items] == [1000, 1] and len(fallbacks) == 1
    assert runtime.fallback_warnings([]) == ([], [])


def test_finish_kills_at_the_cap_and_on_interruption(tmp_path, monkeypatch):
    import time
    from tools.splendorust_batched_eval_20261205 import control
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "OUT", tmp_path / "outputs" / "study")

    def job(name):
        folder = c.OUT / name
        folder.mkdir(parents=True)
        streams = ((folder / "stdout.log").open("xb"), (folder / "stderr.log").open("xb"))
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdout=streams[0],
                                   stderr=streams[1])
        return dict(folder=folder, process=process, streams=streams, started=time.time(), config={})

    capped = job("capped")
    capped["started"] -= 100
    began = time.time()
    record = control.finish(capped, 5)
    assert record["timed_out"] and not record["passed"] and time.time() - began < 20
    assert all(s.closed for s in capped["streams"])

    interrupted = job("interrupted")
    real_wait = interrupted["process"].wait
    calls = []

    def wait(timeout=None):
        calls.append(timeout)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real_wait(timeout=timeout)

    monkeypatch.setattr(interrupted["process"], "wait", wait)
    with pytest.raises(KeyboardInterrupt):
        control.finish(interrupted, 600)
    assert real_wait(timeout=20) is not None                      # killed, not orphaned
    assert not control.finish(interrupted, 600)["passed"] and all(s.closed for s in interrupted["streams"])
