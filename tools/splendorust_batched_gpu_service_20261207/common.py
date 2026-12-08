"""Shared constants and helpers. Model-free: importing this loads no tensor framework.

Design: docs/engineering/splendorust_batched_gpu_service_phase1_20261207.md
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "splendorust_batched_gpu_service_20261207_v1"
TOKENS = 31 * 48            # one position: 1,488 float32 values
OUTPUTS = 83                # 82 policy logits and one tanh value
PHYSICAL_BATCH = 128        # the one GPU batch size of this route (Phase 0: row-invariant, 18x)
MAX_WAIT_SECONDS = 0.002    # start a partial batch once its oldest row has waited this long
STARTUP_SECONDS = 600.0     # the service must build its route and report ready within this
FORWARD_FACTORY = "tools.splendorust_batched_gpu_service_20261207.gpu_forward:build_directml_forward"

_GUARD_RECEIPT = None


def require(condition, message):
    if not condition:
        raise ValueError("BATCHED_GPU_SERVICE: " + message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def bytes_sha256(buffer):
    return hashlib.sha256(memoryview(buffer).cast("B")).hexdigest()


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def startup_guard():
    """AGENTS.md: authenticate the corrected-rules sources once at startup in this process."""
    global _GUARD_RECEIPT
    if _GUARD_RECEIPT is None:
        from tools import future_training_rules_20261021 as guard
        sources = guard.verify_runtime_sources()
        _GUARD_RECEIPT = dict(ruleset_id=guard.RULESET_ID, catalogue_sha256=guard.CATALOGUE_SHA256,
                              turn_contract=guard.TURN_CONTRACT, sources_sha256=digest(sources),
                              pid=os.getpid())
    require(_GUARD_RECEIPT["pid"] == os.getpid(), "guard receipt belongs to this process")
    return dict(_GUARD_RECEIPT)


def load_callable(path):
    """'package.module:function' -> the function (used for the forward factory and the game function)."""
    require(type(path) is str and path.count(":") == 1 and path.startswith("tools."), "callable path")
    import importlib
    module, name = path.split(":")
    function = getattr(importlib.import_module(module), name)
    require(callable(function), "callable target")
    return function
