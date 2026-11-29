import ast,json
from pathlib import Path
import pytest
from tools.splendorust_live4096_resume3_20261123 import common as c

@pytest.mark.parametrize('name,original',[
 ('acceptance','tools/splendorust_live4096_final_audit_20261124/acceptance.py'),
 ('audit','tools/splendorust_live4096_resume3_20261123/live/audit.py')])
def test_exact_source_transform_retains_all_original_checks(name,original):
    recipe=c.read(c.ROOT/'outputs/splendorust_phased_verification_preparation_20261124_01/development/bridge01/transforms.json')
    source=(c.ROOT/original).read_text(encoding='utf-8')
    for transform in recipe[name]:
        assert source.count(transform['before'])==transform['count']
        source=source.replace(transform['before'],transform['after'])
    assert source==(c.ROOT/'tools/splendorust_phased_verification_20261124'/f'{name}.py').read_text(encoding='utf-8')

def test_service_injection_reaches_all_nested_lane_paths():
    from tools.splendorust_phased_verification_20261124 import audit,acceptance
    for function in [audit.verify_lane,audit.verify_stage,audit.verify_recovered_stage,
        acceptance.audit_stage,acceptance.audit_replay,acceptance.audit_qualification,
        acceptance.verify_study,acceptance.verify_recovery_qualification]:
        import inspect
        assert 'services' in inspect.signature(function).parameters
