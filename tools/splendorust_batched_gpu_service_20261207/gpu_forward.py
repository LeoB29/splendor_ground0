"""The production forward: cycle2_r0 on DirectML, the eager full_transformer_primitives_v1
network at one fixed batch. Built exactly as the Phase 0 run_02 eager cells: the GPU copy of
the model is made inside torch.inference_mode, and every call runs inside it.

Importing this module loads nothing; torch and torch_directml load only when the service
process calls build_directml_forward. NOT YET RUN: this needs the user's go and the
qualification plan before it touches the GPU.
"""
from __future__ import annotations

import importlib.metadata
import platform
import warnings

from .common import TOKENS, OUTPUTS, require
from .identity import PRODUCTION_IMPLEMENTATION, route_identity


def build_directml_forward(*, physical_batch, rules):
    import numpy
    import torch
    from tools.splendorust_batched_eval_20261205 import common as phase0, runtime
    from tools.splendorust_gpu_probe_20261105.worker import make_primitive_forward, state_digest
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        runtime.set_one_thread()
        model, manifest, _ = runtime.load_model()
        device, receipt, _ = runtime.select_device()
        with torch.inference_mode():
            device_model = runtime.build_device_model(model, device)
            primitive = make_primitive_forward(torch, device_model)
            weights_sha256 = state_digest(device_model, torch)
    items, fallbacks = runtime.fallback_warnings(captured)
    require(not items and not fallbacks, "no warning while building the GPU route")
    require(weights_sha256 == phase0.WEIGHTS_SHA256, "unchanged cycle2_r0 weights on the GPU")
    shape = (physical_batch, 31, 48)

    def forward(rows):
        require(type(rows) is numpy.ndarray and rows.shape == (physical_batch, TOKENS) and rows.dtype == numpy.dtype("<f4"),
                "fixed GPU batch input")
        with torch.inference_mode():
            out = runtime.dml_call(torch, primitive, torch.from_numpy(rows.reshape(shape)), device)
        require(out.shape == (physical_batch, OUTPUTS), "GPU output shape")
        return numpy.ascontiguousarray(out, dtype="<f4")

    def final_check():
        with torch.inference_mode():
            after = state_digest(device_model, torch)
        require(after == weights_sha256, "GPU weights unchanged at the end of the run")
        return dict(weights_sha256=after)

    forward.final_check = final_check

    versions = dict(python=platform.python_version(), torch=torch.__version__, numpy=numpy.__version__,
                    torch_directml=importlib.metadata.version("torch-directml"))
    identity = route_identity(implementation=PRODUCTION_IMPLEMENTATION, physical_batch=physical_batch,
                              device=receipt["selected"], versions=versions, model_id=manifest["model_id"],
                              weights_sha256=weights_sha256, rules=rules)
    return forward, identity
