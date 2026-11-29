"""Original qualification phase cannot acquire a fresh clock after correction."""
from copy import deepcopy
import pytest
from tools.splendorust_cycle2_20261125 import common as c,execution_v3 as e,launch_v2 as launch


@pytest.mark.parametrize('change',[None,'unix_start','monotonic_start','seconds','boot_identity'])
def test_corrected_qualification_keeps_first_phase_clock(monkeypatch,change):
    item=c.artifact(c.PREP/'collection/actual_qualification01/driver_request.json')
    value=e.read_bound(item);old_clock_item=value['stage_clock'];old=e.read_bound(old_clock_item)
    current={**old,'inherited_clock':old_clock_item}
    if change in ('unix_start','monotonic_start','seconds'):current[change]+=1
    elif change=='boot_identity':current[change]={'wrong':'boot'}
    stage=e.read_bound(value['stage']);stage['original_qualification_clock']=old_clock_item
    synthetic=dict(path='outputs/splendorust_cycle2_preparation_20261125_01/correction02/synthetic_clock.json',bytes=1,sha256='1'*64)
    value=deepcopy(value);value['stage_clock']=synthetic
    original=e.read_bound
    def bound(ref):
        if ref==item:return value
        if ref==synthetic:return current
        return original(ref)
    monkeypatch.setattr(e,'read_bound',bound)
    monkeypatch.setattr(e,'validate_stage',lambda *_:stage)
    if change is None:assert launch.request(item)==value
    else:
        with pytest.raises(ValueError):launch.request(item)
