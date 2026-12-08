"""Model-free saved inputs for Phase 0, authenticated from the adoption record.

Two saved sources, both corrected-rules accepted evidence:
- network inputs: rows of the independently verified cycle-2 training cache
  (root encodings from the accepted cycle-2 collection), selected by a fixed
  stride rule; only their 31x48 float32 tokens and legal masks are used, never
  any target;
- search openings: the first two cycle2_r0 decisions of the first eight
  cycle2_r0 games of accepted R2 block main_00, with their accepted results.

No model, tensor framework or native process is imported here.
"""
from __future__ import annotations

from array import array
import math

from . import common as c

SCHEMA = "splendorust_batched_eval_panel_v1"
CANDIDATES_PER_SLOT = 8
CHUNK_ROWS = 8192
SELECTION_RULE = ("for k in 0..1023: first index i in [floor(k*n/1024), +8) whose float32 token row is finite "
                  "and byte-distinct from every earlier selected row")


def stride_candidates(n, count=c.PANEL_ROWS, spares=CANDIDATES_PER_SLOT):
    """Fixed, content-blind candidate indices per selection slot."""
    c.require(type(n) is int and type(count) is int and n >= count * spares and count > 0,
              "enough cache rows for the fixed stride rule")
    slots = []
    for k in range(count):
        start, stop = (k * n) // count, ((k + 1) * n) // count
        slots.append(list(range(start, min(start + spares, stop))))
    c.require(all(slots), "nonempty candidate slot")
    return slots


def row_finite(raw):
    c.require(type(raw) is bytes and len(raw) == c.ROW_BYTES, "one float32 token row")
    return all(math.isfinite(x) for x in array("f", raw))


def choose_rows(slots, rows_by_index):
    """Pick, per slot, the first finite byte-distinct candidate."""
    chosen, seen = [], set()
    for slot in slots:
        for index in slot:
            raw = rows_by_index[index]
            key = c.sha256_bytes(raw)
            if key not in seen and row_finite(raw):
                seen.add(key)
                chosen.append(dict(cache_index=index, sha256=key))
                break
        else:
            raise c.StudyError("Batched-eval phase 0: no finite distinct row in a stride slot")
    return chosen


def _stream_cache(tokens_item, n, wanted):
    """One pass: authenticate the whole token file and capture wanted rows."""
    import hashlib
    c.require(c.valid_item(tokens_item) and tokens_item["bytes"] == n * c.ROW_BYTES, "exact token array extent")
    path = c.resolve(tokens_item["path"])
    hasher, captured, index = hashlib.sha256(), {}, 0
    with path.open("rb") as stream:
        while index < n:
            block = stream.read(min(CHUNK_ROWS, n - index) * c.ROW_BYTES)
            c.require(block and len(block) % c.ROW_BYTES == 0, "complete token rows")
            hasher.update(block)
            rows = len(block) // c.ROW_BYTES
            for offset in range(rows):
                if index + offset in wanted:
                    captured[index + offset] = block[offset * c.ROW_BYTES:(offset + 1) * c.ROW_BYTES]
            index += rows
        c.require(stream.read(1) == b"", "no trailing token bytes")
    c.require(hasher.hexdigest() == tokens_item["sha256"], "token array identity")
    return captured


def _mask_indices(raw):
    c.require(len(raw) == 81 and all(x in (0, 1) for x in raw), "boolean 81-action mask")
    result = [i for i, x in enumerate(raw) if x == 1]
    c.require(result, "nonempty legal support")
    return result


def network_sources(adoption):
    """Adoption -> committed models -> accepted training cache (no targets read)."""
    commitment = c.read_bound(adoption["source_commitment"])
    c.require(commitment["schema"] == "cycle2_models_committed_v1" and
              commitment["models"][0]["id"] == c.MODEL_ID and
              commitment["models"][0]["weights_sha256"] == c.WEIGHTS_SHA256, "adopted model commitment")
    acceptance = c.read_bound(commitment["corpus_acceptance"])
    c.require(acceptance["schema"] == "cycle2_cache_acceptance_v1" and
              acceptance["status"] == "independently_verified" and acceptance["role"] == "train" and
              acceptance["models"] == 0 and acceptance["optimizer_calls"] == 0, "independently verified cache")
    cache = c.read_bound(acceptance["manifest"])
    c.require(cache["schema"] == "cycle2_cache_v1" and cache["role"] == "train" and
              cache["qualification_only"] is False and cache["historical_data_relabelled"] is False and
              cache["rows"] == acceptance["rows"] and type(cache["rows"]) is int, "accepted training cache manifest")
    for key in ("ruleset_id", "catalogue_sha256", "turn_contract", "origin"):
        c.require(cache[key] == adoption["identity"][key] == acceptance.get(key, cache[key]),
                  "corrected-rules identity: " + key)
    return dict(commitment=adoption["source_commitment"], corpus_acceptance=commitment["corpus_acceptance"],
                cache_manifest=acceptance["manifest"], tokens=cache["arrays"]["tokens"],
                mask=cache["arrays"]["mask"], rows=cache["rows"])


def build_network_panel(sources):
    n = sources["rows"]
    slots = stride_candidates(n)
    wanted = {i for slot in slots for i in slot}
    captured = _stream_cache(sources["tokens"], n, wanted)
    chosen = choose_rows(slots, captured)
    mask_raw = c.read_bytes_bound(sources["mask"])
    c.require(len(mask_raw) == n * 81, "exact mask extent")
    tokens = b"".join(captured[row["cache_index"]] for row in chosen)
    masks = b"".join(mask_raw[row["cache_index"] * 81:(row["cache_index"] + 1) * 81] for row in chosen)
    for k in range(len(chosen)):
        _mask_indices(masks[k * 81:(k + 1) * 81])
    return chosen, tokens, masks


def select_decisions(block, read_game, read_move, verify_source):
    """First two cycle2_r0 moves of the first eight cycle2_r0 games, in block order."""
    c.require(block["cell_id"] == "main_00" and block["status"] == "passed_cycle2_live_block" and
              block["stage"] == "main", "accepted R2 main_00 block")
    games = sorted(block["games"], key=lambda g: (g["spec"]["game_index"], g["spec"]["game_id"]))
    decisions = []
    for record in games:
        if len({d["game_id"] for d in decisions}) == c.SPLIT_GAMES:
            break
        if record["spec"]["candidate"] != c.MODEL_ID or record["status"] != "passed":
            continue
        game = read_game(record["game"])
        c.require(game["schema"] == "cycle2_live_game_v1" and game["spec"] == record["spec"] and
                  game["complete"] is True and game["failure"] is None, "accepted complete R2 game")
        found = 0
        for index, move_item in enumerate(game["moves"]):
            move = read_move(move_item)
            c.require(move["schema"] == "cycle2_live_move_v1" and move["ply"] == index and
                      move["spec"] == record["spec"], "ordered R2 move record")
            if move["model_id"] != c.MODEL_ID:
                continue
            c.require(move["failure"] is None and type(move["observer"]) is dict and
                      move["source"]["path"] == record["decision_sources"][index], "accepted cycle2_r0 decision")
            verify_source(move["source"])
            decisions.append(dict(game_id=record["spec"]["game_id"], game=record["game"], ply=index,
                                  move=move_item, observer=move["observer"], source=move["source"],
                                  r2_decision_seconds=record["timings"][index]))
            found += 1
            if found == c.SPLIT_MOVES_PER_GAME:
                break
        c.require(found == c.SPLIT_MOVES_PER_GAME, "two cycle2_r0 decisions per selected game")
    c.require(len(decisions) == c.SPLIT_GAMES * c.SPLIT_MOVES_PER_GAME, "fixed sixteen R2 openings")
    return decisions


def build(folder=None):
    """Write panel.json plus two small binary arrays; refuses to overwrite."""
    from tools import future_training_rules_20261021 as guard
    folder = c.output_path(folder or (c.OUT / "panel"))
    c.require(not folder.exists(), "fresh panel folder")
    runtime = guard.verify_runtime_sources()
    adoption = c.read_bound(c.ADOPTION)
    c.require(adoption["schema"] == "splendor_working_reference_adoption_v2" and
              adoption["working_reference"] == c.MODEL_ID and adoption["weights_sha256"] == c.WEIGHTS_SHA256 and
              adoption["state_export"]["sha256"] == c.STATE_EXPORT_SHA256 and
              adoption["research_profile"]["sha256"] == c.RESEARCH_PROFILE_SHA256 and
              adoption["identity"] == dict(catalogue_sha256=guard.CATALOGUE_SHA256,
                                           origin="generated_under_declared_rules",
                                           ruleset_id=guard.RULESET_ID, turn_contract=guard.TURN_CONTRACT),
              "exact adopted cycle2_r0 reference under corrected rules")
    sources = network_sources(adoption)
    chosen, tokens, masks = build_network_panel(sources)

    proof = c.read_bound(adoption["accepted_scientific_proof"])
    c.require(proof["schema"] == "cycle2_live_recovery_acceptance_v1" and proof["status"] == "passed" and
              proof["scientific_result"]["status"] == "passed_final_live_science", "accepted R2 science")
    block_item = proof["scientific_result"]["blocks"][0]
    block = c.read_bound(block_item)
    del proof
    decisions = select_decisions(block, c.read_bound, c.read_bound, c.verify_file)
    from tools.splendorust_cycle2_live_recovery_20261201 import verifier
    for decision in decisions:
        accepted = verifier.read_decision_source(decision["source"])
        result = accepted["result"]
        c.require(accepted["status"] == "ok" and result["model_id"] == c.MODEL_ID and
                  result["weights_sha256"] == c.WEIGHTS_SHA256 and result["simulations_quota"] == 512 and
                  result["observer_sha256"] == c.digest(decision["observer"]), "accepted cycle2_r0 search512 result")
        decision.update(r2_inference_calls=result["diagnostics"]["inference_calls"],
                        r2_result_sha256=c.digest(result))

    profile = c.read_bound(adoption["research_profile"])
    c.require(profile["model_id"] == c.MODEL_ID and profile["weights_sha256"] == c.WEIGHTS_SHA256 and
              profile["profile_key"] == c.PROFILE_KEY and profile["iterations"] == 512 and
              profile["world_pool"] == 3 and profile["cpuct"] == .4 and profile["depth"] == 64 and
              profile["ruleset_id"] == guard.RULESET_ID and profile["catalogue_sha256"] == guard.CATALOGUE_SHA256,
              "unchanged cycle2_r0 search512 research profile")
    for item in profile["artifacts"]:
        c.verify_file(item)
    graph_identity = c.read_bound(c.R2_GRAPH_IDENTITY)
    c.require(graph_identity["graph_ir_sha256"] == c.R2_GRAPH_IR_SHA256 and
              graph_identity["accepted_weights_sha256"] == c.WEIGHTS_SHA256, "accepted R2 CPU graph identity")
    parity = c.read_bound(c.R2_GRAPH_PARITY)
    c.require(parity["summary"]["passed"] is True and parity["summary"]["weights_sha256"] == c.WEIGHTS_SHA256 and
              len(parity["fixtures"]) == 11, "accepted R2 graph parity evidence")

    tokens_item = c.save_bytes(folder / "panel_tokens.f32", tokens)
    masks_item = c.save_bytes(folder / "panel_masks.u8", masks)
    value = dict(schema=SCHEMA, study_id=c.STUDY_ID, adoption=c.ADOPTION, model_id=c.MODEL_ID,
                 weights_sha256=c.WEIGHTS_SHA256, state_export=adoption["state_export"],
                 research_profile=adoption["research_profile"], network_sources=sources,
                 selection_rule=SELECTION_RULE, rows=chosen, tokens=tokens_item, masks=masks_item,
                 row_bytes=c.ROW_BYTES, r2_proof=adoption["accepted_scientific_proof"], r2_block=block_item,
                 decisions=decisions, r2_graph_identity=c.R2_GRAPH_IDENTITY, r2_graph_parity=c.R2_GRAPH_PARITY,
                 runtime_sources=runtime, ruleset_id=guard.RULESET_ID, catalogue_sha256=guard.CATALOGUE_SHA256,
                 turn_contract=guard.TURN_CONTRACT, origin="generated_under_declared_rules",
                 targets_read=False, historical_data_relabelled=False,
                 note="network inputs are teacher-collection root encodings used only as inputs; no target is used")
    return c.save_json(folder / "panel.json", value)


def load(panel_item):
    """Worker-side authentication: panel binding, then every row hash."""
    panel = c.read_bound(panel_item)
    c.require(panel["schema"] == SCHEMA and panel["weights_sha256"] == c.WEIGHTS_SHA256 and
              len(panel["rows"]) == c.PANEL_ROWS and panel["row_bytes"] == c.ROW_BYTES, "exact panel schema")
    tokens = c.read_bytes_bound(panel["tokens"])
    masks = c.read_bytes_bound(panel["masks"])
    c.require(len(tokens) == c.PANEL_ROWS * c.ROW_BYTES and len(masks) == c.PANEL_ROWS * 81, "panel extents")
    seen = set()
    for k, row in enumerate(panel["rows"]):
        raw = tokens[k * c.ROW_BYTES:(k + 1) * c.ROW_BYTES]
        c.require(c.sha256_bytes(raw) == row["sha256"] and row["sha256"] not in seen, "panel row identity")
        seen.add(row["sha256"])
    legal = [_mask_indices(masks[k * 81:(k + 1) * 81]) for k in range(c.PANEL_ROWS)]
    c.require(len(panel["decisions"]) == c.SPLIT_GAMES * c.SPLIT_MOVES_PER_GAME, "fixed opening count")
    return dict(panel=panel, tokens=tokens, legal=legal)
