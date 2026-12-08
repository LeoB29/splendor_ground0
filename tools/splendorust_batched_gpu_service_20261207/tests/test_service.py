"""The real service loop (service_main on a thread) with real pipes, shared memory and fake networks."""
from multiprocessing import Pipe
import threading
import time

import pytest

from tools.splendorust_batched_gpu_service_20261207 import wire
from tools.splendorust_batched_gpu_service_20261207.common import bytes_sha256
from tools.splendorust_batched_gpu_service_20261207.client import HostLink
from tools.splendorust_batched_gpu_service_20261207.host import run_games
from tools.splendorust_batched_gpu_service_20261207.identity import scheduler_identity
from tools.splendorust_batched_gpu_service_20261207.journal import read_journal
from tools.splendorust_batched_gpu_service_20261207.service import service_main
from tools.splendorust_batched_gpu_service_20261207.slab import Slab
from tools.splendorust_batched_gpu_service_20261207.tests import fakes

FAKES = "tools.splendorust_batched_gpu_service_20261207.tests.fakes:"


class Rig:
    def __init__(self, tmp_path, *, factory="build_fake_forward", hosts=1, slots_per_host=4, capacity=4,
                 max_wait=0.002, production=False):
        fakes.SEEN.clear()
        self.slots_per_host = slots_per_host
        self.slab = Slab.create(hosts * slots_per_host)
        scheduler = scheduler_identity(physical_batch=capacity, max_wait_seconds=max_wait, hosts=hosts,
                                       slots_per_host=slots_per_host)
        service_hosts, self.links = [], []
        for host_id in range(hosts):
            request_reader, request_writer = Pipe(duplex=False)
            reply_reader, reply_writer = Pipe(duplex=False)
            first = host_id * slots_per_host
            service_hosts.append(dict(host_id=host_id, requests=request_reader, replies=reply_writer,
                                      first_slot=first, slot_count=slots_per_host))
            self.links.append(HostLink(request_writer, reply_reader, self.slab, host_id, first, slots_per_host))
        spec = dict(out_dir=str(tmp_path), slab_name=self.slab.name, slots=self.slab.slots,
                    forward_factory=FAKES + factory, production=production, scheduler=scheduler)
        self.code = None
        self.journal = tmp_path / "service_journal.jsonl"
        self.thread = threading.Thread(target=self._serve, args=(spec, service_hosts), daemon=True)
        self.thread.start()

    def _serve(self, spec, hosts):
        self.code = service_main(spec, hosts)

    def start(self):
        for link in self.links:
            link.start(30.0)

    def finish(self):
        for link in self.links:
            link.close()
        self.thread.join(30.0)
        assert not self.thread.is_alive()
        self.slab.close()
        return read_journal(self.journal)


def games(prefix, count, calls, **extra):
    return [dict(game_id="%s%02d" % (prefix, i), calls=calls, **extra) for i in range(count)]


def play_all(rig, per_host):
    rows = [[] for _ in rig.links]
    threads = [threading.Thread(target=run_games, args=(link, fakes.play, per_host[i]),
                                kwargs=dict(concurrency=rig.slots_per_host, record=rows[i].append)) for i, link in enumerate(rig.links)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60.0)
    return [row for host_rows in rows for row in host_rows]


def test_many_games_get_their_exact_rows_through_fixed_padded_batches(tmp_path):
    rig = Rig(tmp_path, hosts=2, slots_per_host=4, capacity=4)
    rig.start()
    rows = play_all(rig, [games("a", 8, 20), games("b", 8, 20)])
    records = rig.finish()
    assert rig.code == 0 and len(rows) == 16 and all(r["status"] == "ok" and r["callbacks"] == 20 for r in rows)
    kinds = [r["kind"] for r in records]
    assert kinds[0] == "start" and kinds[-1] == "end" and kinds.count("host_closed") == 2
    batches = [r for r in records if r["kind"] == "batch"]
    assert sum(b["rows"] for b in batches) == 320 == records[-1]["rows"]
    assert all(1 <= b["rows"] <= 4 for b in batches) and len(batches) == len(fakes.SEEN)
    for record, seen in zip(batches, fakes.SEEN):
        assert seen.shape == (4, 1488) and not seen[record["rows"]:].any()      # zero-row padding
        assert record["input_sha256"] == bytes_sha256(seen)
        assert record["output_sha256"] == bytes_sha256(fakes.fake_rows(seen))


def test_a_lone_game_gets_single_row_batches(tmp_path):
    rig = Rig(tmp_path, hosts=1, slots_per_host=1, capacity=4)
    rig.start()
    rows = play_all(rig, [games("solo", 1, 5)])
    records = rig.finish()
    assert rows[0]["status"] == "ok" and rig.code == 0
    assert [r["rows"] for r in records if r["kind"] == "batch"] == [1] * 5


@pytest.mark.parametrize("factory, text", [("build_raising_forward", "fake device lost"),
                                           ("build_warning_forward", "no warning during the GPU forward"),
                                           ("build_nan_forward", "finite GPU outputs"),
                                           ("build_float64_forward", "GPU output shape and float32 type")])
def test_any_forward_fault_fails_every_waiting_game_without_retry(tmp_path, factory, text):
    rig = Rig(tmp_path, factory=factory, hosts=2, slots_per_host=4, capacity=4)
    rig.start()
    rows = play_all(rig, [games("a", 8, 30), games("b", 8, 30)])
    statuses = [r["status"] for r in rows]
    assert "ok" not in statuses and len(statuses) == 16 and statuses.count("failed") >= 1
    assert statuses.count("not_started") >= 8             # 4 workers per host: at least 4 games each never start
    assert all(link.failure is not None for link in rig.links)
    with pytest.raises(RuntimeError):
        rig.links[0].open_forward("late")
    records = rig.finish()
    assert rig.code == 3 and records[-1]["kind"] == "failure" and text in records[-1]["error"]
    assert not any(r["kind"] == "end" for r in records)
    assert len(fakes.SEEN) == sum(r["kind"] == "batch" for r in records) + 1       # the faulty forward ran once, no retry


def test_a_deadline_miss_retires_the_slot_and_the_late_reply_is_ignored(tmp_path):
    rig = Rig(tmp_path, factory="build_slow_first_forward", hosts=1, slots_per_host=2, capacity=4)
    rig.start()
    first = play_all(rig, [games("late", 1, 1, allowance=0.2)])
    assert first[0]["status"] == "failed" and "DEADLINE" in first[0]["error"] and first[0]["slot_retired"]
    second = play_all(rig, [games("next", 1, 3)])
    assert second[0]["status"] == "ok" and second[0]["slot"] != first[0]["slot"]
    assert rig.links[0].late_replies == 1 and rig.links[0].failure is None
    records = rig.finish()
    assert rig.code == 0 and records[-1]["kind"] == "end"


def test_more_games_than_slots_survive_a_deadline_miss(tmp_path):
    rig = Rig(tmp_path, factory="build_slow_first_forward", hosts=1, slots_per_host=2, capacity=4)
    rig.start()
    rows = play_all(rig, [[dict(game_id="late", calls=1, allowance=0.2)] + games("g", 5, 4)])
    by_id = {r["game_id"]: r for r in rows}
    assert by_id["late"]["status"] == "failed" and by_id["late"]["slot_retired"]
    assert [by_id["g%02d" % i]["status"] for i in range(5)] == ["ok"] * 5
    assert len({by_id["g%02d" % i]["slot"] for i in range(5)}) == 1             # the one slot left
    rig.finish()
    assert rig.code == 0


def test_games_left_when_every_slot_is_retired_are_not_started(tmp_path):
    rig = Rig(tmp_path, factory="build_slow_first_forward", hosts=1, slots_per_host=1, capacity=4)
    rig.start()
    rows = play_all(rig, [[dict(game_id="late", calls=1, allowance=0.2)] + games("g", 2, 4)])
    assert [r["status"] for r in rows] == ["failed", "not_started", "not_started"]
    assert rows[1]["reason"] == "every slot retired"
    rig.finish()


@pytest.mark.parametrize("items, text", [([(0, 5)], "consecutive request sequence"),
                                         ([(2, 1)], "slot belongs to the sending host"),
                                         ([(0, 1), (0, 2)], "one outstanding row per game slot")])
def test_a_protocol_violation_fails_the_service(tmp_path, items, text):
    rig = Rig(tmp_path, hosts=1, slots_per_host=2, capacity=4)
    rig.start()
    rig.links[0].requests.send_bytes(wire.encode_requests(items))
    for _ in range(100):
        if rig.links[0].failure is not None:
            break
        time.sleep(0.05)
    assert rig.links[0].failure is not None
    records = rig.finish()
    assert rig.code == 3 and text in records[-1]["error"]


def test_a_lost_host_is_journaled_and_the_others_continue(tmp_path):
    rig = Rig(tmp_path, hosts=2, slots_per_host=2, capacity=4)
    rig.start()
    rig.links[0].requests.close()                                          # no bye: the host died
    rows = play_all(rig, [[], games("b", 3, 10)])
    assert [r["status"] for r in rows] == ["ok"] * 3
    records = rig.finish()
    assert rig.code == 0 and records[-1]["lost_hosts"] == [0]
    assert any(r["kind"] == "host_lost" and r["host"] == 0 for r in records)


@pytest.mark.parametrize("factory, production", [("build_fake_forward", True), ("build_wrong_rules_forward", False),
                                                 ("build_failing_factory", False)])
def test_the_service_refuses_an_unfit_route_before_ready(tmp_path, factory, production):
    rig = Rig(tmp_path, factory=factory, production=production)
    with pytest.raises(RuntimeError, match="failed before ready"):
        rig.start()
    records = rig.finish()
    assert rig.code == 3 and [r["kind"] for r in records] == ["failure"]


def test_client_checks_keep_the_cpu_route_messages_and_stop_before_the_service(tmp_path):
    # Known difference (design doc risk 4): an input too large for float32 makes the CPU route
    # raise a torch error; here it is "Nonfinite model input". Either way the decision fails.
    rig = Rig(tmp_path, hosts=1, slots_per_host=1, capacity=4)
    rig.start()
    forward = rig.links[0].open_forward("g")
    adapter = fakes.FakeAdapter(10.0)
    good = fakes.tokens_for("g", 0)
    with pytest.raises(ValueError, match="Malformed public entity tokens"):
        forward.infer(adapter, good[:10], 1)
    with pytest.raises(ValueError, match="single-position"):
        forward.infer(adapter, good + good, 2)
    for bad in (good[:-1] + [float("inf")], [1e39] + good[1:]):
        with pytest.raises(ValueError, match="Nonfinite model input"):
            forward.infer(adapter, bad, 1)
    for bad in (good[:-1] + ["0.5"], good[:-1] + [None]):
        with pytest.raises(ValueError, match="numeric tokens only"):
            forward.infer(adapter, bad, 1)
    with pytest.raises(ValueError, match="finite decision deadline"):
        forward.infer(object(), good, 1)
    with pytest.raises(TimeoutError):
        forward.infer(fakes.FakeAdapter(-1.0), good, 1)
    assert not fakes.SEEN
    outputs = forward.infer(adapter, good, 1)
    assert outputs == [fakes.expected_row(good)] and all(type(x) is float for x in outputs[0])
    assert forward.infer(adapter, tuple(good), 1) == outputs                 # the CPU route takes a tuple too
    assert [r[1:] for r in forward.receipts] == [(0, 1), (0, 2)]
    forward.release()
    records = rig.finish()
    assert rig.code == 0 and records[-1]["batches"] == 2
