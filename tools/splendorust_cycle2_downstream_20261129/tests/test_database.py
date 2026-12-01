import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tools.splendorust_cycle2_downstream_20261129 import database
from tools.splendorust_cycle2_live_downstream_20261129 import control, lane
from tools.splendorust_future_pause_20261122 import test_coordinator as fixture


def admitted(tmp_path):
    before = {"state": {"terminal": False, "scores": [14, 13]}}
    after = {"state": {"terminal": True, "scores": [15, 13]}}
    coord = control.Coordinator.create(
        tmp_path / "coordinator.sqlite",
        lanes={0: dict(game_id="fixture", state=before, lease={"seed": 1})},
        model_deadline_utc=time.time() + 600, total_deadline_utc=time.time() + 900,
        provenance={"test": "committed-response"},
    )
    coord = lane.Coordinator(coord.path)
    token = fixture.dispatch(coord)
    row = dict(before=before, after=after, ply=0, failure=None, source=fixture.source("raw"))
    clock = dict(result={"action": 1}, received_perf_counter_ns=time.perf_counter_ns(), received_utc=time.time())
    # Windows Python 3.12 quantizes GetTickCount64. Supply a receipt already
    # in the past under both original clock checks, as required by record_response.
    while time.monotonic() < clock["received_perf_counter_ns"] / 1e9:
        time.sleep(.01)
    return coord, token, row, clock


def test_wait_before_first_statement(tmp_path):
    with database._connect(tmp_path / "new.sqlite") as db:
        assert db.execute("PRAGMA busy_timeout").fetchone() == (90_000,)
    coord, *_ = admitted(tmp_path)
    with coord._db() as db:
        assert db.execute("PRAGMA busy_timeout").fetchone() == (90_000,)
        assert db.execute("PRAGMA synchronous").fetchone() == (2,)
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)


@pytest.mark.parametrize("hold,persistent", [(61, False), (90, True)])
def test_actual_busy_writer_at_transition(tmp_path, monkeypatch, hold, persistent):
    coord, token, row, clock = admitted(tmp_path)
    response_saved = threading.Event()
    lock_held = threading.Event()
    record = coord.record_response

    def record_then_contend(*args, **kwargs):
        result = record(*args, **kwargs)
        response_saved.set()
        assert lock_held.wait(10)
        return result

    monkeypatch.setattr(coord, "record_response", record_then_contend)
    with ThreadPoolExecutor(max_workers=1) as pool, sqlite3.connect(coord.path) as writer:
        future = pool.submit(lane.commit_move, coord, token, row, clock, fixture.source("transition"))
        assert response_saved.wait(10)
        writer.execute("BEGIN IMMEDIATE")
        began = time.monotonic()
        lock_held.set()
        if persistent:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                # SQLite budgets busy-handler sleeps. Windows may schedule each
                # wake later, so this independent test watchdog needs headroom.
                future.result(timeout=hold + 120)
            assert time.monotonic() - began >= hold - 1
        else:
            time.sleep(hold)
            assert not future.done()
        writer.rollback()
        if not persistent:
            assert future.result(timeout=10)["state"] == row["after"]
    decision = coord.decision_snapshot(token["token_id"])
    assert decision["response"]["receipt"]["received_utc"] == clock["received_utc"]
    assert decision["response"]["receipt"]["received_monotonic"] == clock["received_perf_counter_ns"] / 1e9
    assert decision["deadline_monotonic"] == token["deadline_monotonic"]
    assert decision["status"] == ("RESPONDED" if persistent else "COMMITTED")
    with coord._db() as db:
        assert db.execute("SELECT COUNT(*) FROM decisions").fetchone() == (1,)
    saved = coord.lane_snapshot(0)
    assert saved["next_ply"] == (0 if persistent else 1)
    assert saved["state"] == row["before" if persistent else "after"]
