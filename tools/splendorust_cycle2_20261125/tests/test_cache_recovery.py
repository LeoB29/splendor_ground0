from copy import deepcopy
from pathlib import Path
import pytest
from tools.splendorust_cycle2_20261125 import common as c,audit_cache_v3 as old,audit_cache_v4 as new


def saved_scope():
    return c.read(c.PREP/'collection/actual_qualification03/phase_scopes/engineering_tail_audit.json')


def test_saved_failure_reproduces_and_identical_cross_role_inputs_are_accepted():
    spec=saved_scope();before=deepcopy(spec)
    with pytest.raises(ValueError,match='duplicate or aliased'):old.epoch_for(spec)
    epoch=new.epoch_for(spec);epoch.finish()
    assert spec==before


@pytest.mark.parametrize('change',['sha256','bytes','path'])
def test_conflicting_or_case_aliased_runtime_descriptor_rejects(change):
    spec=saved_scope();item=next(x for x in spec['inputs'] if Path(x['path']).is_absolute())
    if change=='sha256':item[change]='0'*64
    elif change=='bytes':item[change]+=1
    else:item[change]=item[change].swapcase()
    with pytest.raises(ValueError,match='identical canonical descriptor'):new.epoch_for(spec)
