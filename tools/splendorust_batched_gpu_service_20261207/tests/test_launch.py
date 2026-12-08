"""End to end in real processes (spawn): one fake-network service and two game hosts."""
import json

import pytest

from tools.splendorust_batched_gpu_service_20261207 import launch
from tools.splendorust_batched_gpu_service_20261207.journal import read_journal

FAKES = "tools.splendorust_batched_gpu_service_20261207.tests.fakes:"


def run_fake(tmp_path, factory, games):
    return launch.run(out_dir=tmp_path / "run", games=games, play=FAKES + "play", hosts=2, slots_per_host=3,
                      run_seconds=120.0, forward_factory=FAKES + factory, production=False,
                      physical_batch=4, max_wait_seconds=0.002)


def test_processes_play_every_game_and_record_everything(tmp_path):
    games = [dict(game_id="g%02d" % i, calls=25) for i in range(8)] + [dict(game_id="planned", calls=3, fail=True)]
    summary = run_fake(tmp_path, "build_fake_forward", games)
    assert summary["status"] == "ok" and set(summary["exit_codes"].values()) == {0}
    assert summary["game_counts"] == dict(ok=8, failed=1, not_started=0)
    assert not summary["record_problems"] and not summary["stderr_fallback_lines"]
    assert set(summary["journals"]) == {"service_journal.jsonl", "host_00.jsonl", "host_01.jsonl"}
    folder = tmp_path / "run"
    assert json.loads((folder / "run.json").read_text())["status"] == "ok"
    service = read_journal(folder / "service_journal.jsonl")
    assert service[0]["kind"] == "start" and service[-1]["kind"] == "end"
    assert service[0]["notes"]["stderr_file"] == "service_stderr.log" and (folder / "service_stderr.log").exists()
    assert summary["journals"]["service_journal.jsonl"]["lines"] == len(service)
    route_sha256 = service[0]["route_sha256"]
    rows = []
    for host_id in (0, 1):
        host = read_journal(folder / ("host_%02d.jsonl" % host_id))
        assert host[0]["route_sha256"] == route_sha256 and host[-1]["kind"] == "end"
        rows += [r for r in host if r["kind"] == "game"]
    by_id = {r["game_id"]: r for r in rows}
    assert set(by_id) == {g["game_id"] for g in games}
    assert by_id["planned"]["status"] == "failed" and "planned game failure" in by_id["planned"]["error"]
    assert all(r["status"] == "ok" and r["callbacks"] == 25 for k, r in by_id.items() if k != "planned")
    assert service[-1]["rows"] == 8 * 25 + 3 == sum(r["rows"] for r in service if r["kind"] == "batch")


def test_a_failed_route_build_fails_the_run_and_every_host(tmp_path):
    summary = run_fake(tmp_path, "build_failing_factory", [dict(game_id="g", calls=2)])
    assert summary["status"] == "failed"
    assert summary["exit_codes"]["service"] == 3 and summary["exit_codes"]["host_00"] == 3
    assert read_journal(tmp_path / "run" / "service_journal.jsonl")[-1]["kind"] == "failure"


def test_a_backend_fallback_line_on_stderr_fails_the_run(tmp_path):
    summary = run_fake(tmp_path, "build_stderr_fallback_forward", [dict(game_id="g", calls=2)])
    assert summary["status"] == "failed" and len(summary["stderr_fallback_lines"]) == 2
    assert set(summary["exit_codes"].values()) == {0}                     # only the scan catches it


def test_production_needs_the_directml_factory_and_creates_nothing_otherwise(tmp_path):
    with pytest.raises(ValueError):
        launch.run(out_dir=tmp_path / "run", games=[dict(game_id="g", calls=1)], play=FAKES + "play", hosts=1,
                   slots_per_host=1, run_seconds=10.0, forward_factory=FAKES + "build_fake_forward", production=True)
    assert not (tmp_path / "run").exists()
