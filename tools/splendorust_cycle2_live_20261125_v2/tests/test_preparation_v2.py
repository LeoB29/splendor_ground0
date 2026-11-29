"""Exact additive fix for the saved conhost spelling refusal; no model work."""
from pathlib import Path
import inspect
import json
import pytest
from tools.splendorust_cycle2_live_20261125_v2 import preparation,preparation_v2,common as c


def inherited_console():
    plan=c.read(c.ROOT/'outputs/splendorust_live4096_resume3_20261123_01/freeze.json')
    return next(x for x in plan['worker_inputs'] if Path(x['path']).name=='conhost.exe')


def test_only_frozen_console_selection_differs():
    original=Path(preparation.__file__).read_text()
    new=Path(preparation_v2.__file__).read_text()
    helper=inspect.getsource(preparation_v2.frozen_console)+'\n\n'
    assert new.replace(helper,'').replace('console=frozen_console(worker_inputs)',
        "console=Path(__import__('os').environ['SystemRoot'])/'System32/conhost.exe'")==original


def test_actual_saved_windows_spelling_is_retained(monkeypatch):
    descriptor=inherited_console();monkeypatch.setenv('SystemRoot',r'C:\WINDOWS')
    path=preparation_v2.frozen_console([descriptor])
    assert str(path)==descriptor['path'] and c.artifact(path)==descriptor
    failure=c.read(c.PREP/'prepared_clone01/alias_diagnosis.json')
    assert failure['case_aliases'][0]['first']==descriptor


@pytest.mark.parametrize('case',['missing','duplicate','changed_bytes','unrelated'])
def test_no_implicit_console_or_ambiguous_descriptor(case):
    item=inherited_console()
    items=[] if case=='missing' else [item,item] if case=='duplicate' else [dict(item,sha256='0'*64)] if case=='changed_bytes' else [dict(item,path=item['path'].replace('conhost','unrelated'))]
    with pytest.raises(ValueError):preparation_v2.frozen_console(items)
