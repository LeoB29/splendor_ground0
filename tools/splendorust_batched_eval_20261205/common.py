"""Shared constants, exact artifact bindings and exclusive writers.

Model-free. Every output is created exclusively (never overwritten) and only
under this study's own new output root.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "tools.splendorust_batched_eval_20261205"
OUT = ROOT / "outputs" / "splendorust_batched_eval_20261205_01"
BRIEF = "docs/engineering/splendorust_batched_evaluation_brief_20261202.md"
PROTOCOL = "docs/engineering/splendorust_batched_eval_phase0_20261205.md"
STUDY_ID = "splendorust_batched_eval_phase0_20261205"

# Adopted working reference (4 Dec 2026) and its exact bound artifacts.
ADOPTION = dict(path="outputs/splendorust_cycle2_adoption_20261204_01/adoption.json", bytes=6721,
                sha256="0be3dc5aa7ad22659cbcfbc59544a44f4cf2cada007fc56f20a3826a6daeed0b")
MODEL_ID = "cycle2_r0"
WEIGHTS_SHA256 = "b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323"
STATE_EXPORT_SHA256 = "bbe30d7e7456ca047c81dbfc1a0a980da7d44714e9b436be05f6f23f1fda516b"
RESEARCH_PROFILE_SHA256 = "1601c2ed3b8f4a9ece8d8a22e624ad5916091a9da535192a7a47d82f311c1dee"
PROFILE_KEY = "legacy_p3_q512"

# The CPU graph that served cycle2_r0 in accepted R2 cell main_00, lane 0.
_R2_MODEL = ("outputs/splendorust_cycle2_preparation_20261125_01/live_recovery_20261201/live_r02/cells/"
             "main_00/epoch_0000/lane_0/live/services/life_0000/service/models/cycle2_r0/" + WEIGHTS_SHA256)
R2_GRAPH_IDENTITY = dict(path=_R2_MODEL + "/graph_identity.json", bytes=2769,
                         sha256="a423bad99d6384ba998f1479b388fa5232a32009f5b367e3b4e2ef7abb6dbe67")
R2_GRAPH_PARITY = dict(path=_R2_MODEL + "/graph_parity.json", bytes=334852,
                       sha256="616cf08c29d4686ff0a1c9cc66a4f59aae56c984fa0e41f599a2842c65adf373")
R2_GRAPH_IR_SHA256 = "42091636376102d2192ba66e44fc864e63f1d3ab36e5c57e2b6407b5911f00c6"
R2_GRAPH_IR = dict(path=_R2_MODEL + "/graph_ir.txt", bytes=18994, sha256=R2_GRAPH_IR_SHA256)
# The IR text embeds a per-process TorchScript type-name counter (R2's service
# built three graphs, so cycle2_r0 got ___torch_mangle_194). It is removed
# before comparison, as the qualified compiled route also does; the raw hash is
# recorded descriptively only.
MANGLE_PATTERN = r"\.___torch_mangle_\d+"
# Graph identity fields that must equal the accepted R2 route exactly.
GRAPH_IDENTITY_FIELDS = (
    "schema", "backend", "options", "weights_before_sha256",
    "weights_after_sha256", "accepted_weights_sha256", "parameter_count", "supported_batches",
    "input_shape", "output_shape", "dtype", "device", "torch_version", "torch_git_version",
    "numpy_version", "threads", "interop_threads", "mha_fastpath_enabled", "mkldnn_enabled",
    "trace_warning_count", "model_id", "checkpoint_sha256", "state_only_sha256")

WIDTH = 31 * 48
OUTPUTS = 83
ROW_BYTES = WIDTH * 4
OUTPUT_ROW_BYTES = OUTPUTS * 4
PARAMETERS = 4_780_883

# Predeclared Phase 0 design (frozen in PROTOCOL before any measurement).
CPU_BATCHES = (1, 2, 8)
DML_BATCHES = (8, 32, 64, 128, 256, 512)
DML_IMPLEMENTATIONS = ("compiled", "eager")
PANEL_ROWS = 1024
SPLIT_GAMES = 8
SPLIT_MOVES_PER_GAME = 2
SINGLE_CPU = 0                      # R2 lane-0 model pin
LANE_CPUS = (0, 2, 4, 6)            # R2 four model-lane pins (distinct P-cores)
DML_CPUS = tuple(range(12))         # performance-core logical processors
DEVICE_NAME = "AMD Radeon RX 7800 XT"
REFERENCE_LANE_BATCH = 1            # live native callbacks are one row each
LANE_WINDOWS = ((1, 15.0), (2, 15.0), (8, 15.0), (1, 15.0))
LANE_GAP_SECONDS = 2.0
LANE_MAX_START_SKEW_SECONDS = 0.5
# Each timed round runs at least min_batches AND at least min_seconds (3 rounds
# give at least 15 s per cell, like each four-lane window). GC is collected
# before and disabled inside every timed loop, identically on both routes.
CPU_TIMING = dict(rounds=3, warmups=10, min_batches=50, min_seconds=5.0)
DML_TIMING = dict(rounds=3, warmups=5, min_batches=50, min_seconds=5.0)
OBSERVER_CELLS = ("control", "observed", "observed", "control")
OBSERVER_POOLED_LIMIT = 1.05
OBSERVER_PAIRED_LIMIT = 1.10
GO_RATIO = 5.0
PARK_RATIO = 2.0
WORKER_TIMEOUT_SECONDS = dict(cpu_single=1800, cpu_lanes=1200, dml=2400, dml_repeat=1200, split=2700)
MIN_FREE_BYTES = 4 * 1024**3
MAX_STUDY_BYTES = 256 * 1024**2
# Saved-input panel built by `control prepare` on 5 Dec 2026 (model-free).
PANEL = dict(path="outputs/splendorust_batched_eval_20261205_01/panel/panel.json", bytes=137930,
             sha256="8e5cbd8863d0160f49edda402b7daaa9419ca451b29540e67dc927643cac7a40")
# Quiet-machine admission, checked before the run folder exists.
QUIET_SAMPLE_SECONDS = 3.0
QUIET_MAX_SYSTEM_CPU_PERCENT = 15.0
QUIET_MAX_OTHER_PYTHON_CPU_PERCENT = 2.0
NATIVE_SEARCH_NAMES = ("diagnostic_bridge.exe", "splendor-observer-bridge.exe")


class StudyError(ValueError):
    """A violated precondition of this measurement study."""


def require(condition, message):
    if not condition:
        raise StudyError("Batched-eval phase 0: " + str(message))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path, *, block=8 * 1024**2):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(block), b""):
            value.update(chunk)
    return value.hexdigest()


def resolve(path):
    """Workspace-relative POSIX path without traversal; returns an absolute Path."""
    require(type(path) is str and path and not Path(path).is_absolute() and "\\" not in path,
            "relative POSIX workspace path required")
    parts = Path(path).parts
    require(".." not in parts and "." not in parts, "no traversal in workspace path")
    resolved = (ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT.resolve()), "path stays inside the workspace")
    return resolved


def relative(path):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT.resolve()), "artifact inside the workspace")
    return path.relative_to(ROOT.resolve()).as_posix()


def artifact(path):
    path = Path(path)
    return dict(path=relative(path), bytes=path.stat().st_size, sha256=file_sha256(path))


def valid_item(item):
    return (type(item) is dict and set(item) == {"path", "bytes", "sha256"} and type(item["path"]) is str
            and type(item["bytes"]) is int and item["bytes"] >= 0 and type(item["sha256"]) is str
            and len(item["sha256"]) == 64 and all(x in "0123456789abcdef" for x in item["sha256"]))


def read_bytes_bound(item):
    """Read once, then authenticate exactly those bytes (no reread race)."""
    require(valid_item(item), "exact artifact descriptor")
    raw = resolve(item["path"]).read_bytes()
    require(len(raw) == item["bytes"] and sha256_bytes(raw) == item["sha256"],
            "artifact identity mismatch: " + item["path"])
    return raw


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def parse_json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                      parse_constant=lambda v: (_ for _ in ()).throw(StudyError("nonfinite JSON")))


def read_bound(item):
    return parse_json(read_bytes_bound(item))


def verify_file(item):
    """Streaming identity check for large files."""
    require(valid_item(item), "exact artifact descriptor")
    path = resolve(item["path"])
    require(path.is_file() and path.stat().st_size == item["bytes"] and file_sha256(path) == item["sha256"],
            "artifact identity mismatch: " + item["path"])
    return path


def output_path(path):
    path = Path(path).absolute()
    require(path.is_relative_to(OUT), "outputs belong only to this study's new root")
    return path


def _create(path, raw):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return artifact(path)


def save_json(path, value):
    return _create(path, (canonical(value) + "\n").encode("utf-8"))


def publish_json(path, value):
    """Exclusive temporary file, then an atomic rename: readers never see a partial file."""
    path = output_path(path)
    require(not path.exists(), "published signal is new")
    temporary = path.with_name(path.name + ".tmp")
    save_json(temporary, value)
    os.rename(temporary, path)      # fails if the destination appeared meanwhile
    return artifact(path)


def save_json_gz(path, value):
    raw = (canonical(value) + "\n").encode("utf-8")
    return _create(path, gzip.compress(raw, compresslevel=6, mtime=0))


def save_bytes(path, raw):
    require(type(raw) is bytes, "binary artifact bytes")
    return _create(path, raw)


def save_text(path, text):
    require(type(text) is str, "text artifact")
    return _create(path, text.encode("utf-8"))


def read_json_gz(item):
    return parse_json(gzip.decompress(read_bytes_bound(item)))


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)
