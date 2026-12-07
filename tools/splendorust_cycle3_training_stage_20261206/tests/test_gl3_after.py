"""Design D items marked "after": D14 (parent loader on real bytes, torch, about 1 GB), D16 (same-training check) and
D17 (owned qualification). Skipped unless CYCLE3_TRAINING_TESTS_AFTER=1; they also need TR3 at its real path
(CYCLE3_TRAINING_TESTS_REAL_TR3=1, after `cli render`) and, for D16/D17, the records written by the runbook steps.
Run them one at a time, on the machine's free CPUs, after the collection acceptance and closeout.
"""
import pytest

from tools.splendorust_cycle3_20261206 import common as r3, execution
from tools.splendorust_cycle3_training_stage_20261206 import bridge, same_training, stage as st
from conftest import AFTER, REAL_TR3, after

pytestmark = pytest.mark.skipif(not (AFTER and REAL_TR3), reason='design D "after" item: needs the collection '
                                'acceptance, TR3 at its real path and CYCLE3_TRAINING_TESTS_AFTER=1')


@after('D14: torch and the 57 MB parent checkpoint')
def test_d14_parent_loader_on_real_bytes(tr3, plan):
    from tools.splendorust_cycle3_collection_20261206 import teacher
    model = tr3.fit.load_parent(plan)
    assert tr3.fit.architecture.state_digest(model) == tr3.common.PARENT_WEIGHTS
    assert tr3.fit.architecture.group_digests(model) == teacher.GROUPS
    manifest, document = tr3.fit.parent_source.candidate_sources(tr3.common.PARENT_EXPORT)
    assert manifest['source_model_id'] == 'cycle2_r0' and document['weights_sha256'] == tr3.common.PARENT_WEIGHTS


@after('D14: tampered parent records')
@pytest.mark.parametrize('name', ['PARENT_COMMITMENT', 'PARENT_MANIFEST', 'PARENT_EXPORT', 'ADOPTION'])
def test_d14_parent_loader_refuses_a_tampered_record(tr3, plan, monkeypatch, name):
    monkeypatch.setattr(tr3.common, name, dict(getattr(tr3.common, name), sha256='0' * 64))
    with pytest.raises(ValueError):
        tr3.fit.load_parent(plan)


@after('D16: the same-training record written by `same_training run` on CPU 0')
def test_d16_same_training_record():
    item = r3.artifact(r3.PREP / same_training.FOLDER / 'same_training.json')
    value = execution.read_bound(item)
    assert value['schema'] == same_training.SCHEMA and value['status'] == 'passed'
    assert value['order_byte_equal'] is True and value['update_equal'] is True
    assert value['tr3'] == {n: bridge._sha(bridge.render(n)) for n in sorted(bridge.ORIGINALS)}


@after('D17: the owned training qualification written by `cli qualify`')
def test_d17_owned_qualification():
    exit_item = r3.artifact(r3.PREP / st.QUALIFICATION_ROOT / 'observed_exit.json')
    request, result_item, inner = st.check_qualification(exit_item, r3.artifact(r3.PREP / st.QUALIFICATION_FREEZE))
    assert inner['optimizer_calls'] == 16 and inner['initializer_weights_sha256'] == bridge.PARENT_WEIGHTS
    assert request['inputs']['collection_qualification_exit']['path'].endswith(st.COLLECTION_QUALIFICATION_EXIT)
