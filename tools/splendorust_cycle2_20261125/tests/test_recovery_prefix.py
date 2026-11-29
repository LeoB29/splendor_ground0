from copy import deepcopy
from pathlib import Path
import pytest
from tools.splendorust_cycle2_20261125 import common as c,execution_v4 as e,recovery_prefix as r


@pytest.mark.parametrize('field',['implementation_plan','release_item','cell_root','schema','unexpected'])
def test_prefix_cannot_rebind_saved_population(monkeypatch,field):
    item=c.artifact(c.PREP/'correction04/qualification_prefix.json');original=e.read_bound(item)
    inputs=e.read_bound(e.read_bound(original['paused_collection'])['request'])['inputs']
    altered=deepcopy(original);altered[field]='wrong'
    real=e.read_bound
    monkeypatch.setattr(e,'read_bound',lambda ref:altered if ref==item else real(ref))
    with pytest.raises(ValueError):r.validate(item,original['implementation_plan'],original['release_item'],Path(original['cell_root']),inputs)


def test_failed_or_wrong_phase_cannot_be_reused(monkeypatch):
    item=c.artifact(c.PREP/'correction04/qualification_prefix.json');prefix=e.read_bound(item)
    inputs=e.read_bound(e.read_bound(prefix['paused_collection'])['request'])['inputs']
    bad=deepcopy(e.read_bound(prefix['counterexamples']));bad['status']='failed'
    real=e.read_bound
    monkeypatch.setattr(e,'read_bound',lambda ref:bad if ref==prefix['counterexamples'] else real(ref))
    with pytest.raises(ValueError,match='Observed clean stage exit'):r.validate(item,prefix['implementation_plan'],prefix['release_item'],Path(prefix['cell_root']),inputs)
