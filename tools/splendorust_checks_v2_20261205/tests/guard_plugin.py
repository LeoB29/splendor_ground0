"""pytest plugin: install the read-only guard for the output root named in CHECKS_V2_GUARD_OUT."""
import os


def pytest_configure(config):
    from tools.splendorust_checks_v2_20261205 import guard
    out = os.environ.get('CHECKS_V2_GUARD_OUT')
    if not out:
        raise RuntimeError('CHECKS_V2_GUARD_OUT must name the run output root')
    guard.install(out)
