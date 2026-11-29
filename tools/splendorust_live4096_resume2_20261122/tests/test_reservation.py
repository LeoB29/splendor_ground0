"""The storage revision must not redraw the strength sample."""
import pytest
from tools.splendorust_live4096_resume2_20261122 import common as c,schedule
from tools.splendorust_live4096_20261120 import schedule as prior


def test_all_main_games_preserved_and_all_operations_fresh():
    assert schedule.stage_specs('main')==prior.stage_specs('main')
    fresh={schedule.expected_seed('operational',i) for i in range(4)}
    old={prior.expected_seed('operational',i) for i in range(4)}
    main={schedule.expected_seed('main',i) for i in range(1800)}
    assert len(fresh)==4 and not fresh.intersection(old|main)


def test_predecessor_main_freeze_prevents_implicit_sample_reuse(tmp_path,monkeypatch):
    monkeypatch.setattr(schedule,'PRIOR_OUT',tmp_path)
    (tmp_path/'freeze.json').write_text('{}')
    with pytest.raises(ValueError,match='never frozen or launched'):schedule.preserved_main()


def test_wrong_predecessor_qualification_refused(tmp_path,monkeypatch):
    monkeypatch.setattr(schedule,'PRIOR_OUT',tmp_path)
    monkeypatch.setattr(schedule,'PRIOR_PREP',tmp_path)
    (tmp_path/'qualification_freeze.json').write_text('{}')
    with pytest.raises(ValueError,match='Exact accepted predecessor'):schedule.preserved_main()
