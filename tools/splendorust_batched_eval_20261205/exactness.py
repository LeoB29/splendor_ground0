"""Per-row exactness within one route at one fixed physical batch size.

Pure logic: the caller supplies ``forward(slots)``, where ``slots`` is a list
of exactly ``batch`` panel row indices or ``None`` (an all-zero padding row),
and which returns one bytes object (83 float32 values) per slot.

A row is invariant at B when its output bytes are identical in every
arrangement: the base order, a repeat of it, two fixed permutations (other
slots, other companions) and zero-padded partial batches.
"""
from __future__ import annotations

import hashlib

from . import common as c

ARRANGEMENTS = ("alpha", "alpha_repeat", "beta", "gamma")
EXAMPLES = 32
SINGLE_PADDED_ROWS = 16


def permutation(pool, label, batch):
    """Deterministic, content-blind permutation of 0..pool-1."""
    key = lambda i: hashlib.sha256(f"{c.STUDY_ID}|{label}|{batch}|{i}".encode()).hexdigest()
    return sorted(range(pool), key=key)


def chunk(order, batch):
    c.require(len(order) % batch == 0, "pool divisible by the physical batch")
    return [order[i:i + batch] for i in range(0, len(order), batch)]


def arrangements(pool, batch):
    c.require(type(pool) is int and type(batch) is int and pool > 0 and batch > 0 and pool % batch == 0,
              "pool size divisible by batch")
    identity = list(range(pool))
    return {"alpha": chunk(identity, batch), "alpha_repeat": chunk(identity, batch),
            "beta": chunk(permutation(pool, "beta", batch), batch),
            "gamma": chunk(permutation(pool, "gamma", batch), batch)}


def padded_batches(pool, batch):
    """Zero-padded partial batches (none at B=1, where there is nothing to pad)."""
    if batch == 1:
        return []
    result = []
    for r in range(min(SINGLE_PADDED_ROWS, pool)):
        slots = [None] * batch
        slots[(7 * r + 3) % batch] = r
        result.append(slots)
    half = (batch + 1) // 2
    c.require(2 * half <= pool, "enough rows for padded halves")
    result.append(list(range(half)) + [None] * (batch - half))
    result.append([None] * (batch - half) + list(range(half, 2 * half)))
    return result


def slot_changes(groups_a, groups_b):
    """Count rows whose slot differs between two arrangements (descriptive)."""
    where = {}
    for groups, name in ((groups_a, "a"), (groups_b, "b")):
        for batch in groups:
            for slot, row in enumerate(batch):
                where.setdefault(row, {})[name] = slot
    return sum(1 for value in where.values() if value["a"] != value["b"])


def run_suite(forward, pool, batch):
    """Execute every fixed composition once, in a fixed order, and compare bytes."""
    plan = arrangements(pool, batch)
    outputs = {}
    forward_calls = 0
    for name in ARRANGEMENTS:
        rows = [None] * pool
        for slots in plan[name]:
            result = forward(list(slots))
            forward_calls += 1
            c.require(type(result) is list and len(result) == batch, "one output per physical slot")
            for slot, row in enumerate(slots):
                value = result[slot]
                c.require(type(value) is bytes and len(value) == c.OUTPUT_ROW_BYTES, "83 float32 values")
                c.require(rows[row] is None, "each row exactly once per arrangement")
                rows[row] = value
        c.require(all(x is not None for x in rows), "complete arrangement")
        outputs[name] = rows
    reference = outputs["alpha"]
    comparisons = {}
    for name in ARRANGEMENTS[1:]:
        bad = [r for r in range(pool) if outputs[name][r] != reference[r]]
        comparisons[name] = dict(mismatched_rows=len(bad), examples=bad[:EXAMPLES])
    padded_bad, padding_outputs = [], {}
    for slots in padded_batches(pool, batch):
        result = forward(list(slots))
        forward_calls += 1
        c.require(type(result) is list and len(result) == batch, "one output per padded slot")
        for slot, row in enumerate(slots):
            c.require(type(result[slot]) is bytes and len(result[slot]) == c.OUTPUT_ROW_BYTES, "padded output bytes")
            if row is None:
                padding_outputs.setdefault(hashlib.sha256(result[slot]).hexdigest(), 0)
                padding_outputs[hashlib.sha256(result[slot]).hexdigest()] += 1
            elif result[slot] != reference[row]:
                padded_bad.append(row)
    comparisons["zero_padded"] = dict(mismatched_rows=len(set(padded_bad)), examples=sorted(set(padded_bad))[:EXAMPLES],
                                      batches=len(padded_batches(pool, batch)))
    invariant = all(v["mismatched_rows"] == 0 for v in comparisons.values())
    row_hashes = [hashlib.sha256(x).hexdigest() for x in reference]
    return dict(batch=batch, pool=pool, invariant=invariant, comparisons=comparisons,
                forward_calls=forward_calls,
                slot_changes=dict(beta=slot_changes(plan["alpha"], plan["beta"]),
                                  gamma=slot_changes(plan["alpha"], plan["gamma"])),
                zero_row_output_variants=len(padding_outputs),
                alpha_row_sha256=row_hashes, alpha_sha256=hashlib.sha256(b"".join(reference)).hexdigest(),
                arrangement_sha256={name: hashlib.sha256(b"".join(outputs[name])).hexdigest() for name in ARRANGEMENTS},
                alpha_bytes=b"".join(reference))


def alpha_only(forward, pool, batch):
    """Base arrangement only (for the cross-process repeat): row bytes in row order."""
    rows = []
    for slots in arrangements(pool, batch)["alpha"]:
        result = forward(list(slots))
        c.require(type(result) is list and len(result) == batch and
                  all(type(v) is bytes and len(v) == c.OUTPUT_ROW_BYTES for v in result),
                  "one 83-float output per physical slot")
        rows.extend(result)
    return b"".join(rows)


def row_mismatches(a, b):
    """Number of 83-float rows whose bytes differ between two complete panel outputs."""
    c.require(type(a) is bytes and type(b) is bytes and len(a) == len(b) and len(a) % c.OUTPUT_ROW_BYTES == 0,
              "two complete output panels")
    size = c.OUTPUT_ROW_BYTES
    return sum(1 for i in range(0, len(a), size) if a[i:i + size] != b[i:i + size])


def cross_batch(results):
    """Descriptive: rows whose alpha bytes are identical across every batch size of a route."""
    c.require(results and len({len(r["alpha_row_sha256"]) for r in results}) == 1, "same pool across batches")
    pool = len(results[0]["alpha_row_sha256"])
    same = sum(1 for i in range(pool) if len({r["alpha_row_sha256"][i] for r in results}) == 1)
    return dict(batches=[r["batch"] for r in results], rows=pool, rows_identical_across_batches=same)


def public(result):
    """JSON-safe copy without the raw output bytes."""
    return {k: v for k, v in result.items() if k != "alpha_bytes"}
