from pathlib import Path
import tempfile

from tools import future_training_rules_20261021 as rules
from tools.splendorust_cycle2_20261125 import common as c
from tools.splendorust_cycle2_live_20261125_v2 import qualification as frozen_live
from tools.splendorust_cycle2_live_downstream_20261129 import qualification as candidate_live, source_bridge
from tools.splendorust_cycle2_training_downstream_20261129 import qualification


def test_actual_corrected_loader_on_frozen_collector_counterexamples():
    assert rules.verify_runtime_sources() == rules.SOURCE_HASHES
    request = c.read(c.PREP / "training/actual_qualification01/request.json")
    root = c.PREP / "training/downstream_20261129_01/tests"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="loader_", dir=root))
    result = qualification.structural_cache(request["inputs"]["collection_qualification_exit"], directory)
    assert result["status"] == "passed"
    c.publish(directory / "test_result.json", result)


def test_live_qualification_cases_and_adapter_parity():
    assert candidate_live.build_plan() == frozen_live.build_plan()
    assert source_bridge.verify()["status"] == "passed"


def test_unchanged_scientific_sources():
    pairs = {
        ("splendorust_cycle2_live_20261125_v2", "splendorust_cycle2_live_downstream_20261129"):
            ("adapters", "clock", "verifier", "schedule", "acceptance", "qualification"),
        ("splendorust_cycle2_training_20261125_v3", "splendorust_cycle2_training_downstream_20261129"):
            ("corpus", "fit", "offline", "qualification"),
    }
    for (old, new), names in pairs.items():
        for name in names:
            assert (c.ROOT / "tools" / old / (name + ".py")).read_text() == (
                c.ROOT / "tools" / new / (name + ".py")).read_text()
