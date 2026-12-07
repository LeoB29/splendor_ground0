"""LV3 source inventory (new module): every stage binds every LV3 module, the R2 originals and the A0 helpers.

Same rule as R2's inventory.py (which stays frozen): a stage must bind every candidate module at its current bytes
before use. The copied execution.validate_stage calls require_candidate_sources() at every stage, driver and worker
start, so an edit to any LV3 module, any R2 original the bridge renders from, or the A0 helpers refuses the stage.
"""
from . import common as c

PACKAGE = c.ROOT / 'tools/splendorust_cycle3_live_20261207'


def candidate_paths():
    from . import bridge
    paths = set(PACKAGE.glob('*.py'))
    paths |= {c.ROOT / p for p in bridge.ORIGINALS.values()}
    paths |= {c.ROOT / p for p in bridge.RELIED_ON if p.startswith(bridge.A0)}
    return sorted(paths)


def candidate_sources():
    return [c.artifact(p) for p in candidate_paths()]


def require_candidate_sources(stage):
    c.require(type(stage) is dict and type(stage.get('sources')) is list, 'Complete frozen stage source closure')
    indexed = {item['path']: item for item in stage['sources']}
    c.require(all(indexed.get(item['path']) == item for item in candidate_sources()),
              'Stage must bind every LV3 module, R2 original and A0 helper at its current bytes before use')
