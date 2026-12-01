"""Recovery source inventory: the frozen downstream candidate packages plus this recovery package.

Same rule as tools/splendorust_cycle2_downstream_20261129/inventory.py (which stays frozen): a stage
must bind every candidate module before use. The recovery adds its own top-level modules.
"""
from tools.splendorust_cycle2_20261125 import common as c
from tools.splendorust_cycle2_downstream_20261129 import inventory as downstream

RECOVERY = c.ROOT / 'tools/splendorust_cycle2_live_recovery_20261201'


def candidate_sources():
    items = {item['path']: item for item in downstream.candidate_sources()}
    for path in sorted(RECOVERY.glob('*.py')):
        item = c.artifact(path)
        items[item['path']] = item
    return [items[key] for key in sorted(items)]


def require_candidate_sources(stage):
    indexed = {item['path']: item for item in stage['sources']}
    c.require(all(indexed.get(item['path']) == item for item in candidate_sources()),
              'Stage must bind the complete downstream and recovery implementation before use')
