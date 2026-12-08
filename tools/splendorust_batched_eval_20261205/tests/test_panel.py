"""Panel selection and authentication on synthetic files in a temporary root."""
from array import array
import hashlib

import pytest

from tools.splendorust_batched_eval_20261205 import common as c
from tools.splendorust_batched_eval_20261205 import panel as p


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "OUT", tmp_path / "outputs" / "study")
    return tmp_path


def token_row(seed):
    return array("f", [float(seed)] + [float((seed * 31 + i) % 97) / 7 for i in range(1, c.WIDTH)]).tobytes()


def test_stride_candidates_are_bounded_and_disjoint():
    slots = p.stride_candidates(227525)
    assert len(slots) == c.PANEL_ROWS and all(len(s) == p.CANDIDATES_PER_SLOT for s in slots)
    flat = [i for s in slots for i in s]
    assert len(flat) == len(set(flat)) and max(flat) < 227525 and slots[0][0] == 0
    with pytest.raises(c.StudyError):
        p.stride_candidates(100)


def test_choose_rows_skips_duplicates_and_nonfinite():
    nan_row = array("f", [float("nan")] + [0.0] * (c.WIDTH - 1)).tobytes()
    rows = {0: token_row(1), 1: token_row(2), 2: token_row(1), 3: nan_row, 4: token_row(3)}
    chosen = p.choose_rows([[0, 1], [2, 3, 4]], rows)
    assert [x["cache_index"] for x in chosen] == [0, 4]
    assert chosen[0]["sha256"] == hashlib.sha256(token_row(1)).hexdigest()
    with pytest.raises(c.StudyError):
        p.choose_rows([[0], [2, 3]], rows)


def test_mask_indices():
    assert p._mask_indices(bytes([0, 1] + [0] * 79)) == [1]
    with pytest.raises(c.StudyError):
        p._mask_indices(bytes(81))
    with pytest.raises(c.StudyError):
        p._mask_indices(bytes([2] + [0] * 80))


def test_stream_cache_authenticates_whole_file(sandbox):
    rows = [token_row(i) for i in range(20)]
    path = sandbox / "tokens.raw"
    path.write_bytes(b"".join(rows))
    item = dict(path="tokens.raw", bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    captured = p._stream_cache(item, 20, {3, 17})
    assert captured == {3: rows[3], 17: rows[17]}
    with pytest.raises(c.StudyError):
        p._stream_cache(dict(item, sha256="0" * 64), 20, {3})


def spec(index, candidate="cycle2_r0"):
    return dict(game_index=index, game_id="main_%04d_s0" % index, candidate=candidate)


def test_select_decisions_takes_first_two_cycle2_moves_of_first_eight_games():
    games, moves = {}, {}
    block_games = []
    for g in range(12):
        s = spec(g, "cycle2_r1" if g % 3 == 0 else "cycle2_r0")
        move_items, sources = [], []
        for ply in range(6):
            key = "m%d_%d" % (g, ply)
            source = dict(path="src/%s.json.gz" % key, bytes=1, sha256="a" * 64)
            moves[key] = dict(schema="cycle2_live_move_v1", ply=ply, spec=s, failure=None, observer={"ply": ply},
                              source=source, model_id=(s["candidate"] if ply % 2 == g % 2 else "larger_r0"))
            move_items.append(key)
            sources.append(source["path"])
        games["g%d" % g] = dict(schema="cycle2_live_game_v1", spec=s, complete=True, failure=None, moves=move_items)
        block_games.append(dict(spec=s, status="passed", game="g%d" % g, decision_sources=sources,
                                timings=[float(i) for i in range(6)]))
    block = dict(cell_id="main_00", status="passed_cycle2_live_block", stage="main", games=list(reversed(block_games)))
    verified = []
    decisions = p.select_decisions(block, games.__getitem__, moves.__getitem__, verified.append)
    assert len(decisions) == 16 and len(verified) == 16
    assert [d["game_id"] for d in decisions[::2]] == ["main_%04d_s0" % g for g in (1, 2, 4, 5, 7, 8, 10, 11)]
    assert all(moves["m%s_%d" % (d["game_id"][5:9].lstrip("0") or "0", d["ply"])]["model_id"] == "cycle2_r0"
               for d in decisions)
    assert decisions[0]["ply"] == 1 and decisions[1]["ply"] == 3 and decisions[2]["ply"] == 0


def test_load_authenticates_every_row(sandbox):
    folder = c.OUT / "panel"
    rows = [token_row(i) for i in range(c.PANEL_ROWS)]
    masks = bytes([1] + [0] * 80) * c.PANEL_ROWS
    tokens_item = c.save_bytes(folder / "panel_tokens.f32", b"".join(rows))
    masks_item = c.save_bytes(folder / "panel_masks.u8", masks)
    value = dict(schema=p.SCHEMA, weights_sha256=c.WEIGHTS_SHA256, row_bytes=c.ROW_BYTES,
                 rows=[dict(cache_index=i, sha256=hashlib.sha256(r).hexdigest()) for i, r in enumerate(rows)],
                 tokens=tokens_item, masks=masks_item, decisions=[{}] * 16)
    item = c.save_json(folder / "panel.json", value)
    loaded = p.load(item)
    assert loaded["legal"][0] == [0] and len(loaded["tokens"]) == c.PANEL_ROWS * c.ROW_BYTES
    value["rows"][5]["sha256"] = "0" * 64
    bad = c.save_json(folder / "panel_bad.json", value)
    with pytest.raises(c.StudyError):
        p.load(bad)


def test_writers_are_exclusive_and_confined(sandbox):
    item = c.save_json(c.OUT / "a.json", {"x": 1})
    assert c.read_bound(item) == {"x": 1}
    with pytest.raises(FileExistsError):
        c.save_json(c.OUT / "a.json", {"x": 2})
    with pytest.raises(c.StudyError):
        c.save_json(sandbox / "elsewhere.json", {})
    with pytest.raises(c.StudyError):
        c.resolve("../escape.json")
    with pytest.raises(c.StudyError):
        c.read_bound(dict(item, sha256="f" * 64))
    with pytest.raises(c.StudyError):
        c.parse_json(b'{"a":1,"a":2}')
    gz = c.save_json_gz(c.OUT / "b.json.gz", {"y": [1, 2]})
    assert c.read_json_gz(gz) == {"y": [1, 2]}
