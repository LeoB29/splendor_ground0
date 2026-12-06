"""pytest plugin: bind the A0 read helpers before the frozen package's own tests run."""


def pytest_configure(config):
    from tools.splendorust_checks_v2_20261205 import reads
    reads.bind_r2()
