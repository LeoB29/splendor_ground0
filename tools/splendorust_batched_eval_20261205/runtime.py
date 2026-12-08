"""Model runtimes. Tensor frameworks are imported only inside functions.

CPU route: the exact frozen TorchScript graph that served cycle2_r0 in R2
(tools.splendorust_inference_opt_20261025.graph), one thread, checked against
the accepted R2 graph identity and its eleven recorded parity outputs.

DirectML route: the existing full-transformer primitive form of the same
network (tools.splendorust_gpu_probe_20261105), float32, unchanged weights;
'compiled' traces and freezes it at one fixed physical batch with the options
of the qualified GPU16 compiled route; 'eager' runs it directly.
"""
from __future__ import annotations

import copy
import re
import struct

import psutil

from . import common as c

COMPILE_OPTIONS = dict(trace_check_trace=False, trace_strict=True, freeze_optimize_numerics=False,
                       input_dtype="torch.float32", input_device="selected DirectML GPU",
                       input_shape="[B, 31, 48] at the fixed physical batch B")


def pin(cpus):
    process = psutil.Process()
    process.cpu_affinity(list(cpus))
    c.require(sorted(process.cpu_affinity()) == sorted(cpus), "exact CPU pin")
    return sorted(cpus)


def memory():
    info = psutil.Process().memory_info()
    return dict(rss_bytes=info.rss, peak_working_set_bytes=getattr(info, "peak_wset", None),
                private_bytes=getattr(info, "private", None))


def set_one_thread():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    c.require(torch.get_num_threads() == 1 and torch.get_num_interop_threads() == 1, "one-thread runtime")


def load_model():
    """Adopted cycle2_r0 via the accepted live loader (byte-exact, CPU, eval)."""
    from tools.splendorust_cycle2_live_recovery_20261201 import checkpoint
    adoption = c.read_bound(c.ADOPTION)
    item = adoption["state_export"]
    c.require(item["sha256"] == c.STATE_EXPORT_SHA256, "adopted state export")
    model, manifest = checkpoint.load_candidate(item)
    c.require(manifest["model_id"] == c.MODEL_ID and manifest["metadata"]["weights_sha256"] == c.WEIGHTS_SHA256,
              "exact adopted weights")
    return model, manifest, checkpoint


def build_cpu_route(model, manifest, folder):
    """Same trace/freeze/warm code and identity annotations as the R2 service."""
    from tools.splendorust_inference_opt_20261025 import graph
    folder = c.output_path(folder)
    folder.mkdir(parents=True, exist_ok=False)

    def graph_save(path, value):
        if path.name == "graph_identity.json":
            value = dict(value, checkpoint_sha256=manifest["source_checkpoint"]["sha256"],
                         state_only_sha256=manifest["checkpoint"]["sha256"], model_id=c.MODEL_ID,
                         accepted_weights_sha256=manifest["metadata"]["weights_sha256"])
        return c.save_json(path, value)

    forward = graph.build_graph(model, folder, graph_save)
    identity = c.parse_json((folder / "graph_identity.json").read_bytes())
    accepted = c.read_bound(c.R2_GRAPH_IDENTITY)
    differences = [k for k in c.GRAPH_IDENTITY_FIELDS if identity.get(k) != accepted.get(k)]
    c.require(not differences, "CPU graph differs from the accepted R2 route: " + ",".join(differences))
    ir = compare_graph_ir((folder / "graph_ir.txt").read_bytes(), c.read_bytes_bound(c.R2_GRAPH_IR))
    c.require(ir["normalized_equal"], "CPU graph IR differs from the accepted R2 graph beyond type-name counters")
    forward.identity = identity
    return forward, dict(identity=identity, graph_ir=ir)


def normalized_graph_ir(raw):
    """IR text without TorchScript's per-process type-name counters."""
    return re.sub(c.MANGLE_PATTERN, "", raw.decode("utf-8"))


def compare_graph_ir(fresh, accepted):
    """Required: equal after removing counters. Raw hashes are descriptive only."""
    a, b = normalized_graph_ir(fresh), normalized_graph_ir(accepted)
    return dict(normalized_equal=a == b, raw_equal=fresh == accepted,
                fresh_sha256=c.sha256_bytes(fresh), fresh_bytes=len(fresh),
                accepted_sha256=c.sha256_bytes(accepted), accepted_bytes=len(accepted),
                normalized_sha256=c.sha256_bytes(a.encode("utf-8")),
                accepted_normalized_sha256=c.sha256_bytes(b.encode("utf-8")),
                mangle_pattern=c.MANGLE_PATTERN)


def float32_bits(rows):
    return struct.pack("<" + "f" * sum(len(r) for r in rows), *[x for r in rows for x in r])


def reproduce_r2_parity(forward):
    """All eleven recorded R2 parity fixtures must reproduce bit for bit."""
    parity = c.read_bound(c.R2_GRAPH_PARITY)
    evidence = {e["fixture_id"]: e for e in parity["evidence"]}
    rows = []
    for fixture in parity["fixtures"]:
        outputs = forward.infer(None, fixture["tokens"], fixture["batch"])
        expected = evidence[fixture["fixture_id"]]["candidate_outputs"]
        rows.append(dict(fixture_id=fixture["fixture_id"], batch=fixture["batch"],
                         float32_bits_equal=float32_bits(outputs) == float32_bits(expected),
                         exact_float_equal=outputs == expected))
    passed = len(rows) == 11 and all(r["float32_bits_equal"] and r["exact_float_equal"] for r in rows)
    c.require(passed, "accepted R2 parity outputs not reproduced")
    return dict(passed=passed, fixtures=rows, source=c.R2_GRAPH_PARITY)


def panel_tensor(torch, tokens, slots):
    """Physical batch from panel rows; None is an all-zero padding row."""
    import numpy
    zero = bytes(c.ROW_BYTES)
    raw = b"".join(zero if r is None else tokens[r * c.ROW_BYTES:(r + 1) * c.ROW_BYTES] for r in slots)
    array = numpy.frombuffer(raw, dtype="<f4").reshape(len(slots), 31, 48).copy()
    return torch.from_numpy(array)


def output_rows(array, batch):
    c.require(array.dtype.str == "<f4" and array.shape == (batch, c.OUTPUTS), "float32 [B, 83] host output")
    raw = array.tobytes(order="C")
    return [raw[i * c.OUTPUT_ROW_BYTES:(i + 1) * c.OUTPUT_ROW_BYTES] for i in range(batch)]


def cpu_call(torch, compiled, x):
    """Timed CPU scope: prepared host tensor -> frozen graph -> host float32 copy."""
    out = compiled(x)
    return out.contiguous().numpy().copy()


def select_device():
    import torch_directml
    from tools.splendorust_gpu_probe_20261105.worker import select_device as probe_select
    device, receipt = probe_select(torch_directml, c.DEVICE_NAME)
    c.require(device.type == "privateuseone" and device.index == receipt["selected"]["index"], "selected GPU device")
    return device, receipt, torch_directml


def device_memory(torch_directml, index):
    try:
        raw = torch_directml.gpu_memory(index, 1)
        values = list(raw)
        total = sum(values) if all(c.finite_number(v) for v in values) else None
        return dict(gpu_memory_mb_per_tile=values, total_mb=total,
                    semantics="torch_directml.gpu_memory(device, mb_per_tile=1), as reported")
    except BaseException as error:   # descriptive only; never affects routing
        return dict(error=repr(error)[:512])


def build_device_model(model, device):
    import torch
    from tools.splendorust_gpu_probe_20261105.worker import validate_architecture, state_digest
    validate_architecture(model, torch)
    device_model = copy.deepcopy(model).to(device)
    device_model.eval()
    c.require(all(t.device == device for t in device_model.state_dict().values()), "every weight on the GPU")
    c.require(state_digest(device_model, torch) == c.WEIGHTS_SHA256, "unchanged weights on the GPU")
    return device_model


def build_dml_route(device_model, device, batch, implementation, folder):
    """One fixed physical batch; no alternative option, fallback or retry."""
    import torch
    from tools.splendorust_gpu_probe_20261105.worker import make_primitive_forward
    from tools.splendorust_gpu_compiled_20261105.compilation import graph_description, validate_graph_pair
    c.require(implementation in c.DML_IMPLEMENTATIONS and batch in c.DML_BATCHES, "declared route cell")
    primitive = make_primitive_forward(torch, device_model)
    if implementation == "eager":
        return primitive, dict(implementation="eager", batch=batch)
    folder = c.output_path(folder)
    with torch.inference_mode():
        example = torch.zeros((batch, 31, 48), dtype=torch.float32).to(device, non_blocking=False)
    traced = torch.jit.trace(primitive, example, check_trace=False, strict=True)
    traced_graph = str(traced.inlined_graph) + "\n"
    traced_description = graph_description(traced.inlined_graph)
    frozen = torch.jit.freeze(traced, optimize_numerics=False)
    frozen_graph = str(frozen.inlined_graph) + "\n"
    frozen_description = graph_description(frozen.inlined_graph)
    validate_graph_pair(traced_description, frozen_description)
    receipt = dict(implementation="compiled", batch=batch, options=COMPILE_OPTIONS,
                   traced_graph=c.save_text(folder / ("traced_graph_b%03d.txt" % batch), traced_graph),
                   frozen_graph=c.save_text(folder / ("frozen_graph_b%03d.txt" % batch), frozen_graph),
                   frozen_fingerprint=frozen_description["fingerprint"],
                   math_sequence_sha256=c.digest(frozen_description["math_sequence"]),
                   operator_inventory=frozen_description["operator_inventory"])
    return frozen, receipt


def dml_call(torch, route, x, device):
    """Timed DirectML scope: host tensor -> GPU -> forward -> blocking host float32 copy."""
    device_input = x.to(device, non_blocking=False)
    out = route(device_input)
    return out.detach().to("cpu", non_blocking=False).contiguous().numpy().copy()


MAX_DISTINCT_WARNINGS = 256


def fallback_warnings(captured):
    """Distinct (category, message) pairs with counts, so a per-call warning cannot bloat the record.

    Fallbacks are detected over every distinct message before the record is capped.
    """
    from tools.splendorust_gpu_probe_20261105.worker import is_backend_fallback
    counts = {}
    for w in captured:
        key = (w.category.__name__, str(w.message)[:2048])
        counts[key] = counts.get(key, 0) + 1
    items = [dict(category=k[0], message=k[1], count=n) for k, n in counts.items()]
    fallbacks = [w for w in items if is_backend_fallback(w["message"])]
    return items[:MAX_DISTINCT_WARNINGS], fallbacks[:MAX_DISTINCT_WARNINGS]


def route_rejection(error):
    """'candidate_rejected'/'unsupported_operation' for a valid negative; None for a technical fault."""
    from tools.splendorust_gpu_compiled_20261105.compilation import rejection_kind
    from tools.splendorust_gpu_probe_20261105.worker import QualificationFailure
    if isinstance(error, QualificationFailure):
        return "candidate_rejected"
    return rejection_kind(error)
