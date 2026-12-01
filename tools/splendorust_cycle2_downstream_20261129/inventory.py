"""Bind all four candidate packages alongside the original frozen dependencies."""
from pathlib import Path

from tools.splendorust_cycle2_20261125 import common as c


PACKAGES = (
    "splendorust_cycle2_downstream_20261129", "splendorust_cycle2_training_downstream_20261129",
    "splendorust_cycle2_live_downstream_20261129", "splendorust_cycle2_binding_downstream_20261129",
)
RETRY = c.ROOT / "tools/splendorust_cycle2_recovery_20261128"


def candidate_sources():
    paths = [RETRY / "outer_custody.py", RETRY / "job_snapshot.py"]
    for package in PACKAGES:
        paths.extend((c.ROOT / "tools" / package).glob("*.py"))
    return [c.artifact(path) for path in sorted(paths)]


def c201_sources():
    """Frozen c201 collection modules and diagnosis that the coordinator imports or re-reads."""
    from tools.splendorust_cycle2_20261125 import reproduction_c201
    folder = c.ROOT / "tools/splendorust_cycle2_20261125"
    paths = [folder / "reproduction_c201.py", folder / "launch_recovery_c201.py",
             folder / "pipeline_recovery_c201.py", reproduction_c201.FAILED]
    return [c.artifact(path) for path in paths]


def require_candidate_sources(stage):
    indexed = {item["path"]: item for item in stage["sources"]}
    c.require(all(indexed.get(item["path"]) == item for item in candidate_sources()),
              "Stage must bind the complete downstream implementation before use")
