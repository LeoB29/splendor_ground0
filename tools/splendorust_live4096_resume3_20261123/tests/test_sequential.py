"""Adversarial, model-free checks for the live4096 sequential decision path."""
from copy import deepcopy
import math
import pytest
from tools.splendorust_live4096_resume3_20261123 import sequential as s,statistical_qualification as q


def calibrated():
    return dict(schema=q.SCHEMA,status='passed',configuration=s.configuration(),configuration_sha256=s.digest(s.configuration()),
        acceptance=dict(null_family_simultaneous_upper_max=.024,all_null_directions_pass=True,
            power_simultaneous_lower_min=.70,power_is_launch_gate=False,power_user_notice_required=True,
            calibration_validation_seeds_disjoint=True,production_scalar_vector_agreement=True))


def test_fixed_user_approved_rule():
    x=s.configuration()
    assert x['looks_games']==list(range(400,3601,400)) and x['obf_constant']==2.18
    assert x['sample_pair_variance_floor']==.05 and x['lower_tail_alpha']==.025
    assert x['player_threshold']==x['harm_threshold']==.5 and x['teacher_tier'] is False
    assert x['outcome_rule']=='sequential_superiority' and x['designated_adoption_candidate']=='larger_r0'
    assert x['automatic_promotion'] is False and x['seed_selection'] is False
    assert x['observed_55_percent_gate'] is False and x['each_seat_gate'] is False
    assert x['precedence']==['superiority','harm','maximum_sample','futility','continue']


@pytest.mark.parametrize('scores,expected',[([1,1],1),([1,.5],.75),([1,0],.5),([.5,.5],.5),([0,.5],.25),([0,0],0)])
def test_pair_credit(scores,expected):assert s.pair_score(scores)==expected


@pytest.mark.parametrize('scores',[[1],[1,0,1],[True,0],[.25,0],[math.nan,0]])
def test_invalid_games(scores):
    with pytest.raises(ValueError):s.pair_score(scores)


@pytest.mark.parametrize('score',[True,math.nan,math.inf,-.25,.1,1.25,'0.5'])
def test_invalid_pair(score):
    with pytest.raises(ValueError):s.analyze_pairs([score]*200,calibrated())


@pytest.mark.parametrize('n',[0,1,199,201,399,1801,2000])
def test_no_extra_peeks_or_extension(n):
    with pytest.raises(ValueError):s.analyze_pairs([.5]*n,calibrated())


def test_pair_integer_moments_and_independent_audit():
    scores=[0,1]*100;r=s.analyze_pairs(scores,calibrated())
    assert r['look']['score']==.5 and r['look']['sample_pair_variance']==50/199
    assert r['look']['pair_numerator_square_sum']==1600
    assert s.verify_analysis(scores,calibrated(),r)['status']=='passed'


def test_degenerate_pairs_keep_floor():
    r=s._look([2]*200)
    assert r['sample_pair_variance']==0 and r['variance_used']==.05
    assert r['lower']<.5<r['upper'] and not r['superiority_pass']


def test_superiority_and_harm_and_no_extension():
    win=s.analyze_pairs([1]*200,calibrated());loss=s.analyze_pairs([0]*200,calibrated())
    assert win['classification']=='proven_better' and win['pooled_recipe_superiority']
    assert loss['classification']=='proven_worse' and not loss['pooled_recipe_superiority']
    for scores in ([1]*400,[0]*400):
        with pytest.raises(ValueError,match='after an earlier'):s.analyze_pairs(scores,calibrated())


def test_futility_minimum_strict_probability(monkeypatch):
    monkeypatch.setattr(s,'_conditional_power',lambda *args:0.)
    assert not s._look([2]*200)['futility_pass']
    assert s._look([2]*400)['stop_reason']=='futility'
    monkeypatch.setattr(s,'_conditional_power',lambda *args:.1)
    assert not s._look([2]*400)['futility_pass']


def test_stop_precedence(monkeypatch):
    monkeypatch.setattr(s,'_conditional_power',lambda *args:0.)
    assert s._look([4]*400)['stop_reason']=='superiority'
    assert s._look([0]*400)['stop_reason']=='harm'
    assert s._look([2]*1800)['stop_reason']=='maximum_sample'


def test_exact_threshold_is_not_positive_or_harm(monkeypatch):
    monkeypatch.setattr(s,'_tail_criticals',lambda *args:(0.,0.,0.))
    r=s._look([2]*200)
    assert r['lower']==r['upper']==.5 and not r['superiority_pass'] and not r['harm_pass']


def test_maximum_sample_unresolved_and_independently_verified():
    scores=([1]*21+[0]*19)*45
    r=s.analyze_pairs(scores,calibrated())
    assert r['stop_reason']=='maximum_sample' and r['classification']=='unresolved'
    assert s.verify_analysis(scores,calibrated(),r)['status']=='passed'


@pytest.mark.parametrize('field',['score','sample_pair_variance','lower','upper','conditional_power_player','third_central_moment',
    'standardized_third_moment','lower_critical_value','upper_critical_value'])
def test_changed_arithmetic_rejected(field):
    scores=[0,1]*100;r=s.analyze_pairs(scores,calibrated());r['looks'][0][field]+=.001
    with pytest.raises(ValueError):s.verify_analysis(scores,calibrated(),r)


@pytest.mark.parametrize('key,value',[('stop',True),('classification','proven_better'),('pair_scores_sha256','bad'),('games',402),('automatic_promotion',True)])
def test_changed_top_level_rejected(key,value):
    scores=[0,1]*100;r=s.analyze_pairs(scores,calibrated());r[key]=value
    with pytest.raises(ValueError):s.verify_analysis(scores,calibrated(),r)


def test_bad_calibration_rejected_but_low_power_not_gate():
    s.validate_calibration(calibrated())
    for key,value in [('null_family_simultaneous_upper_max',.02501),('all_null_directions_pass',False),
                      ('calibration_validation_seeds_disjoint',False),('production_scalar_vector_agreement',False),('power_is_launch_gate',True)]:
        proof=calibrated();proof['acceptance'][key]=value
        with pytest.raises(ValueError):s.validate_calibration(proof)


def test_preserved_v2_tail_math():
    from tools.splendorust_sixworld512_20261114_v2 import sequential as old
    for n in s.LOOKS:
        scores=([0,1,2,3,4]*((n+4)//5))[:n]
        a=s._look(scores);b=old._look(scores)
        for key in ('score','sample_pair_variance','variance_used','third_central_moment','standardized_third_moment',
                    'critical_value','lower_critical_value','upper_critical_value','lower','upper','conditional_power_player'):
            assert a[key]==b[key]


def test_guards_widen_and_cubic_moment():
    pos=s._look([0]*180+[4]*20);neg=s._look([0]*20+[4]*180)
    assert pos['upper_critical_value']>pos['lower_critical_value']>pos['critical_value']
    assert neg['lower_critical_value']>neg['upper_critical_value']>neg['critical_value']
    assert math.isclose(pos['lower'],1-neg['upper'],abs_tol=1e-14)
    nums=[0]*40+[1]*20+[2]*80+[3]*30+[4]*30;row=s._look(nums)
    assert math.isclose(row['third_central_moment'],sum((n/4-row['score'])**3 for n in nums)/200,abs_tol=1e-15)


@pytest.fixture
def schedule():
    return [dict(pair_index=i,pair_id=f'p{i:04d}',candidate=s.CANDIDATES[i%2],setup_sha256=f'{i:064x}',
                 game_ids=[f'g{i:04d}s0',f'g{i:04d}s1']) for i in range(1800)]


def completed(schedule,n=200):return [dict(x,game_scores=[1.,0.]) for x in schedule[:n]]


def test_schedule_order_not_finish_order_and_outside_unscored(schedule):
    records=completed(schedule,202);records[-1]['game_scores']=[0.,0.];records[-2]['game_scores']=[1.,1.]
    records=records[::-1]
    result=s.analyze_ordered(schedule,records,calibrated(),200)
    assert result['decision']['look']['score']==.5 and result['selected_pair_ids']==[x['pair_id'] for x in schedule[:200]]
    assert result['outside_decision_set_pair_ids']==['p0200','p0201'] and result['outside_decision_set_scores_used'] is False
    assert s.verify_ordered(schedule,records,calibrated(),200,result)['status']=='passed'


def test_barrier_requires_complete_prefix(schedule):
    records=completed(schedule,201)[1:]
    with pytest.raises(ValueError,match='Barrier'):s.analyze_ordered(schedule,records,calibrated(),200)


@pytest.mark.parametrize('mutation',['duplicate_setup','unbalanced','duplicate_game','index','duplicate_pair'])
def test_schedule_mutation_rejected(schedule,mutation):
    if mutation=='duplicate_setup':schedule[1]['setup_sha256']=schedule[0]['setup_sha256']
    if mutation=='unbalanced':schedule[1]['candidate']='larger_r0'
    if mutation=='duplicate_game':schedule[1]['game_ids'][0]=schedule[0]['game_ids'][0]
    if mutation=='index':schedule[1]['pair_index']=0
    if mutation=='duplicate_pair':schedule[1]['pair_id']=schedule[0]['pair_id']
    with pytest.raises(ValueError):s.validate_schedule(schedule)


def test_assignment_substitution_and_duplicate_completed_rejected(schedule):
    records=completed(schedule);records[0]['candidate']='larger_r1'
    with pytest.raises(ValueError):s.ordered_pairs(schedule,records,200)
    records=completed(schedule);records.append(records[0])
    with pytest.raises(ValueError):s.ordered_pairs(schedule,records,200)


def test_designated_seed_never_selected_by_score(schedule):
    records=[dict(x,game_scores=[.5,.5] if x['candidate']=='larger_r0' else [1.,1.]) for x in schedule[:200]]
    r=s.analyze_ordered(schedule,records,calibrated(),200)
    assert r['outcome']['pooled_recipe_proven_better']
    assert r['outcome']['designated_candidate']=='larger_r0' and not r['outcome']['designated_candidate_sanity_pass']
    assert not r['outcome']['adoption_consideration_supported'] and not r['outcome']['automatic_promotion']
    assert not r['outcome']['designated_candidate_individually_proven_better']


def test_historical_seat_gate_does_not_override_approved_superiority(schedule):
    records=[dict(x,game_scores=[1.,.5] if i%5 else [1.,0.]) for i,x in enumerate(schedule[:200])]
    r=s.analyze_ordered(schedule,records,calibrated(),200)
    assert r['decision']['classification']=='proven_better'
    assert r['pooled_descriptive']['seats'][1]<.5 and not r['pooled_descriptive']['historical_gates']['all_pass']
    assert r['outcome']['adoption_consideration_supported'] and r['outcome']['user_decision_required']


def test_changed_ordered_report_rejected(schedule):
    records=completed(schedule);r=s.analyze_ordered(schedule,records,calibrated(),200)
    r['per_candidate']['larger_r1']['score']+=.001
    with pytest.raises(ValueError):s.verify_ordered(schedule,records,calibrated(),200,r)


def test_grid_plan_and_power_is_not_gate():
    assert q.plan()['maximum_simultaneous_null_upper']==.025 and q.plan()['power_is_launch_gate'] is False
    assert q.plan()['power_user_notice_threshold']==.75
    grid=q.distributions();assert grid==q.distributions()
    assert {r['mean'] for r in grid}=={.02,.1,.25,.48,.5,.52,.75,.9,.98}
    assert len({r['case_id'] for r in grid})==len(grid)
    for row in grid:
        assert abs(sum(row['probabilities'])-1)<1e-12
        assert abs(sum(x*p for x,p in zip(s.SCORES,row['probabilities']))-row['mean'])<1e-12


def test_binomial_bounds_and_scalar_vector_agreement():
    assert q._cp_bound(2400,100000,.0001,True)>.024
    assert q._cp_bound(0,100000,.0001,False)==0 and q._cp_bound(100000,100000,.0001,True)==1
    assert q.implementation_agreement(lambda:None)==dict(passed=True,scheduled_looks_checked=1080,seed=202611142805)
