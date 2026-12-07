"""Shared fixtures for the LV3 tests (model-free; no game, stage, driver, GPU job or timing run).

Run pinned to CPUs 10-11 at below-normal priority, with PYTHONDONTWRITEBYTECODE=1:
  python -B -m pytest -p no:cacheprovider tools/splendorust_cycle3_live_20261207/tests

TR3 (tools/splendorust_cycle3_training_20261206) must NOT exist at its forced path until the collection admission
(GL3 B.7). LV3's checkpoint module imports TR3, so TR3 is rendered by the frozen GL3 bridge into a session temporary
root put on sys.path (`tools` is a namespace package), exactly as GL3's own tests do. With
CYCLE3_LIVE_TESTS_REAL_TR3=1 (after GL3 `cli render`) the tests use TR3 at its real path.
"""
import importlib
import os
import sys
from types import SimpleNamespace

import pytest

from tools.splendorust_cycle3_training_stage_20261206 import bridge as gl3

REAL = gl3.ROOT
TR3_REAL = REAL / gl3.PACKAGE
REAL_TR3 = os.environ.get('CYCLE3_LIVE_TESTS_REAL_TR3') == '1'
LV3 = 'tools.splendorust_cycle3_live_20261207'
PREP3 = REAL / 'outputs/splendorust_cycle3_preparation_20261206_01'


@pytest.fixture(autouse=True)
def tr3_never_at_forced_path():
    if not REAL_TR3:
        assert not TR3_REAL.exists(), 'TR3 must not exist at its forced path before the collection admission'
    yield
    if not REAL_TR3:
        assert not TR3_REAL.exists(), 'A test created TR3 at its forced path'


@pytest.fixture(scope='session', autouse=True)
def tr3_base(tmp_path_factory):
    if REAL_TR3:
        assert TR3_REAL.is_dir()
        return REAL
    assert not TR3_REAL.exists()
    base = tmp_path_factory.mktemp('tr3_render')
    assert gl3.write(base) == list(gl3.ORIGINALS)
    gl3.verify(base, frozen=False)
    sys.path.insert(0, str(base))
    return base


class Modules(SimpleNamespace):
    def __getattr__(self, name):
        return importlib.import_module(LV3 + '.' + name)


@pytest.fixture(scope='session')
def lv3(tr3_base):
    return Modules()


@pytest.fixture(scope='session')
def root():
    from tools.splendorust_cycle3_20261206 import common
    return common
