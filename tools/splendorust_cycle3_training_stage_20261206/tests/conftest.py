"""Shared fixtures for the GL3/TR3 tests (design D, G.2).

TR3 (tools/splendorust_cycle3_training_20261206) is rendered by the GL3 bridge into a session temporary root, which
is put on sys.path; `tools` is a namespace package, so `tools.splendorust_cycle3_training_20261206` then imports from
there. TR3 must NOT exist at its forced repository path while the collection runs (B.7): every test checks that before
and after it runs. With CYCLE3_TRAINING_TESTS_REAL_TR3=1 (after cli render) the tests use TR3 at its real path.
Items marked "after" in design D are skipped unless CYCLE3_TRAINING_TESTS_AFTER=1.
"""
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tools.splendorust_cycle3_training_stage_20261206 import bridge

REAL = bridge.ROOT
TR3_REAL = REAL / bridge.PACKAGE
REAL_TR3 = os.environ.get('CYCLE3_TRAINING_TESTS_REAL_TR3') == '1'
AFTER = os.environ.get('CYCLE3_TRAINING_TESTS_AFTER') == '1'
PLAN = REAL / 'outputs/splendorust_cycle3_preparation_20261206_01/cycle/plan.json'
IMPLEMENTATION = REAL / 'outputs/splendorust_cycle3_preparation_20261206_01/collection/prepared01/effective/implementation_plan.json'
TR3_MODULES = ('common', 'corpus', 'fit', 'offline', 'qualification', 'seal', 'worker')


@pytest.fixture(autouse=True)
def tr3_never_at_forced_path():
    if not REAL_TR3:
        assert not TR3_REAL.exists(), 'TR3 must not exist at its forced path before the collection admission'
    yield
    if not REAL_TR3:
        assert not TR3_REAL.exists(), 'A test created TR3 at its forced path'


@pytest.fixture(scope='session')
def tr3_base(tmp_path_factory):
    if REAL_TR3:
        assert TR3_REAL.is_dir()
        bridge.verify(REAL, frozen=False)
        return REAL
    assert not TR3_REAL.exists()
    base = tmp_path_factory.mktemp('tr3_render')
    assert bridge.write(base) == list(bridge.ORIGINALS)
    bridge.verify(base, frozen=False)
    sys.path.insert(0, str(base))
    return base


@pytest.fixture(scope='session')
def tr3(tr3_base):
    loaded = {name: importlib.import_module(bridge.MODULE + '.' + name) for name in TR3_MODULES}
    origin = Path(loaded['common'].__file__).resolve()
    assert origin == (tr3_base / bridge.PACKAGE / 'common.py').resolve()
    return SimpleNamespace(base=tr3_base, **loaded)


@pytest.fixture(scope='session')
def real_plan_text():
    return PLAN.read_text(encoding='utf-8')


@pytest.fixture
def plan(real_plan_text):
    return json.loads(real_plan_text)


@pytest.fixture(scope='session')
def implementation_text():
    return IMPLEMENTATION.read_text(encoding='utf-8')


def after(reason):
    return pytest.mark.skipif(not AFTER, reason='design D "after" item: ' + reason)
