"""Collector copy smoke test: imports, cycle-3 identity values and the new seed domain."""
import importlib
import inspect

import pytest

MODULES = ('common', 'schedule', 'data', 'service', 'collector', 'control', 'audit', 'replay',
           'qualification', 'owner', 'adapters', 'preparation', 'teacher')


@pytest.mark.parametrize('name', MODULES)
def test_every_collector_module_imports_from_the_cycle3_package(name):
    module = importlib.import_module('tools.splendorust_cycle3_collection_20261206.' + name)
    assert module.__name__.startswith('tools.splendorust_cycle3_collection_20261206.')


def test_cycle3_identity_values():
    from tools.splendorust_cycle3_collection_20261206 import common as c
    assert c.TEACHER == 'cycle2_r0'
    assert c.WEIGHTS == 'b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323'
    assert c.SCHEMA == 'splendorust_cycle3_collection_v1'
    assert c.PREP == c.ROOT / 'outputs/splendorust_cycle3_preparation_20261206_01/collection'
    assert c.OUT == c.ROOT / 'outputs/splendorust_cycle3_collection_20261206_01'
    assert (c.INTERNAL_SECONDS, c.COMPLETE_SECONDS) == (119., 120.)


def test_new_seed_domain_with_unchanged_split_sizes():
    from tools.splendorust_cycle3_collection_20261206 import schedule
    from tools.splendorust_cycle2_collection_20261125_v3 import schedule as cycle2
    assert schedule.DOMAIN == 'splendorust_cycle3_collection_20261206_v1' != cycle2.DOMAIN
    assert schedule.COUNTS == cycle2.COUNTS == {'train': 4096, 'validation': 128, 'offline': 128}
    built, old = schedule.build(), cycle2.build()
    assert built['schema'] == 'cycle3_schedule_v1' and len(built['cells']) == 272
    assert {s['teacher_id'] for s in built['specifications']} == {'cycle2_r0'}
    assert {s['purpose'] for s in built['specifications']} == {'fresh_corrected_cycle3_source'}
    assert {s['purpose'] for s in schedule.engineering()} == {'engineering_qualification_only'}
    ours = {s['seed_decimal'] for s in built['specifications'] + schedule.engineering()}
    theirs = {s['seed_decimal'] for s in old['specifications'] + cycle2.engineering()}
    assert len(ours) == 4356 and not ours & theirs
    assert schedule.assert_disjoint(sorted(theirs))['status'] == 'passed'


def test_capture_purpose_and_teacher_loader():
    from tools.splendorust_cycle3_collection_20261206 import adapters, preparation
    assert "purpose='cycle3_corrected_cycle2_r0_selfplay_capture'" in inspect.getsource(preparation.prepare)
    # Design 7.1: both loader sites use teacher.py; ModelOpponent stays from RES3.
    for function in (adapters.initialize, adapters.initialize_reference):
        source = inspect.getsource(function)
        assert '    from . import teacher as checkpoint' in source.splitlines()
        assert 'splendorust_live4096_resume3_20261123 import checkpoint' not in source
    assert ('from tools.splendorust_live4096_resume3_20261123.live.adapters import ModelOpponent'
            in inspect.getsource(adapters.initialize_reference))
    assert 'splendorust_live4096_resume3_20261123 import checkpoint' not in inspect.getsource(adapters)
