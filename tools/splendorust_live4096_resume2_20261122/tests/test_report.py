"""Post-exit report formatting and two-chart fixture; never a playing result."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import pytest
from tools.splendorust_live4096_resume2_20261122 import report,acceptance,common as c


def inputs():
    candidate=dict(score=.54,ci95=[.49,.59],seats=[.55,.53])
    analysis=dict(decision=dict(look=dict(pairs=600,score=.54,lower=.501,upper=.579),
        classification='proven_better',stop_reason='superiority'),elo=27.85,adjusted_elo_interval=[.69,55.35],
        per_candidate=dict(larger_r0=deepcopy(candidate),larger_r1=deepcopy(candidate)),
        outcome=dict(adoption_consideration_supported=True),
        pooled_descriptive=dict(historical_gates=dict(score_at_least_55=False,ordinary_lower_above_50=True,each_seat_at_least_50=True)))
    accepted=dict(games=1200,parallel_play_seconds=8*3600,newly_completed_game_endings=256,
        move_timings_seconds=acceptance.timing_summary([.5,1,2,3,4,5]),
        timeout_forfeits=1,serial_replay_games=12,serial_replay_decisions=666)
    summary=dict(games=1200);claim=dict(unix_origin=1000.)
    exited=dict(time=datetime.fromtimestamp(1000.+48*3600,tz=timezone.utc).isoformat())
    return analysis,accepted,summary,exited,claim


def test_report_facts_separate_full_sample_and_second_recovery_throughput():
    value=report.facts(*inputs())
    assert value['games']==1200 and value['pairs']==600
    assert value['recovery_endings']==256 and value['play_seconds']==8*3600
    assert value['recovery_endings_per_hour']==32 and value['total_seconds']==48*3600
    assert value['benchmark_label']=='twice_amended_recovered_benchmark'
    assert value['disclosed_interrupted_move_retries']==8 and value['original_attempt_status']=='incomplete_preserved'
    assert 'play_games_per_hour' not in value and 'play_speedup_vs_19_games_per_hour' not in value


def test_elo_endpoints_and_unbounded_labels():
    assert report.elo_label('negative_infinity')=='-infinity'
    assert report.elo_label('positive_infinity')=='+infinity'
    assert report.elo_label(None)=='unbounded'


def test_report_rejects_mismatched_accepted_sample():
    values=list(inputs());values[2]['games']=400
    with pytest.raises(ValueError):report.facts(*values)


@pytest.mark.parametrize('classification',['proven_better','proven_worse','unresolved'])
def test_all_report_outcomes_are_careful_and_signposted(classification):
    data=report.facts(*inputs());data['classification']=classification
    if classification!='proven_better':data['outcome']['adoption_consideration_supported']=False
    text=report.markdown(data,[Path('score.png'),Path('timing.png')])
    for phrase in ('What this result establishes','The next step','The broader picture','EF8A','512',
        'all 944 completed games','92 accepted moves','eight explicitly authorized interrupted moves',
        '256 new game endings','32.0 endings/h','not a whole-benchmark throughput',
        'timeout forfeits','not a separate superiority proof' if classification=='proven_better' else 'No automatic promotion'):
        assert phrase in text.replace('**','')
    assert 'original attempt remains incomplete' in text and 'first recovery remains incomplete' in text
    assert '19-games/h' not in text and 'speedup estimate' in text
    assert 'superhuman' in text and text.count('![')==2


def test_report_cannot_begin_without_actual_exit_evidence(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'OUT',tmp_path);monkeypatch.setattr(c,'PLAN',tmp_path/'freeze.json')
    (tmp_path/'freeze.json').write_text('{}')
    with pytest.raises(FileNotFoundError):report.load_completed()


def test_at_most_two_standalone_readable_figures(tmp_path):
    paths=report.charts(tmp_path,report.facts(*inputs()))
    assert len(paths)==2 and all(p.suffix=='.png' and p.stat().st_size>10000 for p in paths)
    from PIL import Image
    for path in paths:
        with Image.open(path) as image:
            assert image.size[0]>=1200 and image.size[1]>=600
