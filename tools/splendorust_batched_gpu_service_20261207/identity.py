"""Route and scheduler identity. Every record carries the route identity digest, so GPU
results can never be mistaken for the frozen CPU route (float32 outputs differ from it)."""
from __future__ import annotations

from .common import SCHEMA, PHYSICAL_BATCH, digest, require

PRODUCTION_IMPLEMENTATION = "directml_full_transformer_primitives_v1_eager"
PRODUCTION_MODEL = ("cycle2_r0", "b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323")
ROUTE_KEYS = {"schema", "kind", "implementation", "physical_batch", "padding", "row_placement", "numerics",
              "inference_mode", "device", "versions", "model_id", "weights_sha256", "rules",
              "cpu_equivalent", "qualified"}


def route_identity(*, implementation, physical_batch, device, versions, model_id, weights_sha256, rules):
    """What decides the numbers: implementation, fixed batch, device, versions and weights."""
    identity = dict(schema=SCHEMA, kind="batched_gpu_route", implementation=implementation,
                    physical_batch=physical_batch, padding="zero_rows", row_placement="packed_fifo",
                    numerics="float32_unchanged_precision", inference_mode=True, device=device,
                    versions=versions, model_id=model_id, weights_sha256=weights_sha256, rules=rules,
                    cpu_equivalent=False, qualified=False)
    validate_route(identity, production=False)
    return identity


def validate_route(identity, *, production):
    require(type(identity) is dict and set(identity) == ROUTE_KEYS, "route identity keys")
    require(identity["schema"] == SCHEMA and identity["kind"] == "batched_gpu_route", "route identity schema")
    require(type(identity["physical_batch"]) is int and identity["physical_batch"] > 0, "fixed physical batch")
    require(identity["cpu_equivalent"] is False, "a GPU route is never the CPU route")
    require(identity["qualified"] is False, "qualification is recorded separately, never self-declared")
    rules = identity["rules"]
    require(type(rules) is dict and {"ruleset_id", "catalogue_sha256", "turn_contract", "sources_sha256"} <= set(rules),
            "corrected rules bound into the route")
    if production:
        require(identity["implementation"] == PRODUCTION_IMPLEMENTATION, "production implementation")
        require(identity["physical_batch"] == PHYSICAL_BATCH, "production physical batch")
        require((identity["model_id"], identity["weights_sha256"]) == PRODUCTION_MODEL, "production weights")
    return digest(identity)


def scheduler_identity(*, physical_batch, max_wait_seconds, hosts, slots_per_host):
    """How rows are gathered. It does not change outputs if the route is row-invariant (to qualify)."""
    require(type(hosts) is int and hosts > 0 and type(slots_per_host) is int and slots_per_host > 0, "host layout")
    require(type(max_wait_seconds) is float and 0.0 <= max_wait_seconds <= 0.1, "bounded gather wait")
    return dict(schema=SCHEMA, kind="batched_gpu_scheduler", physical_batch=physical_batch,
                max_wait_seconds=max_wait_seconds, hosts=hosts, slots_per_host=slots_per_host,
                slots=hosts * slots_per_host, one_outstanding_row_per_game=True,
                batching_inside_one_search=False, retry=False, cpu_fallback=False)
