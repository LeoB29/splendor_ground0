"""Model-free stand-ins: a row-invariant elementwise 'network' and a game that only makes
callbacks. Plain float32 multiply-add, so every row's output is exact and independent of
its batch position and companions."""
from __future__ import annotations

import hashlib
import os
import struct
import sys
import time
import warnings

from tools.splendorust_batched_gpu_service_20261207.common import TOKENS, OUTPUTS, require
from tools.splendorust_batched_gpu_service_20261207.identity import route_identity

FAKE_IMPLEMENTATION = "fake_elementwise_test_only"
SEEN = []                       # batches seen by in-process fakes (tests reset it)


def fake_rows(rows):
    return rows[:, :OUTPUTS] * rows.dtype.type(0.5) + rows[:, OUTPUTS:2 * OUTPUTS] * rows.dtype.type(0.25)


def expected_row(tokens):
    import numpy
    return fake_rows(numpy.array([tokens], dtype="<f4"))[0].tolist()


def tokens_for(game_id, call):
    base = int(hashlib.sha256(("%s|%d" % (game_id, call)).encode()).hexdigest()[:6], 16)
    return [((base + 31 * i) % 1009) / 1009.0 - 0.5 for i in range(TOKENS)]


def _identity(physical_batch, rules, implementation=FAKE_IMPLEMENTATION):
    return route_identity(implementation=implementation, physical_batch=physical_batch, device=dict(name="none"),
                          versions=dict(fake="1"), model_id="fake", weights_sha256="0" * 64, rules=rules)


def _make(physical_batch, rules, mutate=None):
    import numpy
    state = dict(calls=0)

    def forward(rows):
        require(rows.shape == (physical_batch, TOKENS) and rows.dtype == numpy.dtype("<f4"), "fake input")
        state["calls"] += 1
        SEEN.append(rows.copy())
        out = numpy.ascontiguousarray(fake_rows(rows), dtype="<f4")
        return mutate(state["calls"], out) if mutate else out
    return forward


def build_fake_forward(*, physical_batch, rules):
    return _make(physical_batch, rules), _identity(physical_batch, rules)


def build_raising_forward(*, physical_batch, rules):
    def mutate(call, out):
        if call >= 3:
            raise RuntimeError("fake device lost")
        return out
    return _make(physical_batch, rules, mutate), _identity(physical_batch, rules)


def build_warning_forward(*, physical_batch, rules):
    def mutate(call, out):
        if call >= 2:
            warnings.warn("fake operator fell back to the CPU")
        return out
    return _make(physical_batch, rules, mutate), _identity(physical_batch, rules)


def build_nan_forward(*, physical_batch, rules):
    def mutate(call, out):
        if call >= 2:
            out[-1, 0] = float("nan")              # even a padding row fails the service
        return out
    return _make(physical_batch, rules, mutate), _identity(physical_batch, rules)


def build_slow_first_forward(*, physical_batch, rules):
    def mutate(call, out):
        if call == 1:
            time.sleep(0.6)
        return out
    return _make(physical_batch, rules, mutate), _identity(physical_batch, rules)


def build_float64_forward(*, physical_batch, rules):
    def mutate(call, out):
        return out.astype("<f8") if call >= 2 else out
    return _make(physical_batch, rules, mutate), _identity(physical_batch, rules)


def build_stderr_fallback_forward(*, physical_batch, rules):
    sys.stderr.write("fake: operator fallback to the CPU\n")
    sys.stderr.flush()
    os.write(2, b"fake native layer: aten::thing not supported on DirectML\n")
    return _make(physical_batch, rules), _identity(physical_batch, rules)


def build_failing_factory(*, physical_batch, rules):
    raise RuntimeError("fake route build failed")


def build_wrong_rules_forward(*, physical_batch, rules):
    return _make(physical_batch, rules), _identity(physical_batch, dict(rules, ruleset_id="other"))


class FakeAdapter:
    def __init__(self, seconds):
        self.active_deadline = time.perf_counter() + seconds


def play(game, forward):
    """A fake game: game['calls'] sequential callbacks, each checked against the exact fake."""
    adapter = FakeAdapter(game.get("allowance", 60.0))
    hasher = hashlib.sha256()
    for call in range(game["calls"]):
        tokens = tokens_for(game["game_id"], call)
        outputs = forward.infer(adapter, tokens, 1)
        require(outputs == [expected_row(tokens)], "exact fake output for this row")
        hasher.update(struct.pack("<83f", *outputs[0]))
    if game.get("fail"):
        raise ValueError("planned game failure")
    return dict(calls=game["calls"], outputs_sha256=hasher.hexdigest())
