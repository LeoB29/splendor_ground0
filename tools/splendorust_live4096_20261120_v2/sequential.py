"""Frozen pair-level live4096 sequential decisions, with no model/game execution.

Tail arithmetic is copied from the qualified six-world v2 rule. Independent
setups, balanced fixed seeds, and schedule-order looks are mandatory. Approximate
bounds are finite-grid qualified, not a distribution-free confidence sequence.
"""
from __future__ import annotations
import hashlib,json,math
from statistics import NormalDist

SCHEMA='live4096_sequential_v1'
MAX_PAIRS=1800
LOOKS=tuple(range(200,1801,200))
SCORES=(0.,.25,.5,.75,1.)
OBF_CONSTANT=2.18
VARIANCE_FLOOR=.05
ALPHA=.025
PLAYER_THRESHOLD=.5
HARM_THRESHOLD=.5
TARGET_SCORE=1/(1+10**(-17/400))
FUTILITY_THRESHOLD=.1
FUTILITY_MIN_PAIRS=400
CANDIDATES=('larger_r0','larger_r1')
DESIGNATED_CANDIDATE='larger_r0'
OUTCOME_RULE='sequential_superiority'
ND=NormalDist()

def require(value,message):
    if not value:raise ValueError('LIVE4096_SEQUENTIAL: '+message)

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()

def configuration():
    return dict(schema=SCHEMA,max_pairs=MAX_PAIRS,max_games=2*MAX_PAIRS,
        looks_pairs=list(LOOKS),looks_games=[2*n for n in LOOKS],pair_score_support=list(SCORES),
        unit='complete_swapped_seat_pair',mean_target='balanced_two_fixed_candidate_expected_game_score',
        candidates=list(CANDIDATES),pairs_per_candidate_per_block=100,
        shared_setups_between_candidates=False,decision_order='frozen_schedule_prefix',barrier_before_next_block=True,
        obf_constant=OBF_CONSTANT,sample_pair_variance_floor=VARIANCE_FLOOR,
        skewness_guard='conservative_first_order_studentized_tail_inflation',
        student_t_guard='add_(z^3+z)/(4*(n-1))_to_both_tails',
        critical_values=[OBF_CONSTANT*math.sqrt(MAX_PAIRS/n) for n in LOOKS],
        lower_tail_alpha=ALPHA,upper_tail_alpha=ALPHA,
        interval='simulation_qualified_skew_guarded_studentized_OBF_shaped_approximation',
        distribution_free_guarantee=False,player_threshold=PLAYER_THRESHOLD,harm_threshold=HARM_THRESHOLD,
        teacher_tier=False,observed_55_percent_gate=False,each_seat_gate=False,
        target_elo=17,target_score=TARGET_SCORE,futility_min_pairs=FUTILITY_MIN_PAIRS,
        futility_probability=FUTILITY_THRESHOLD,futility='final_look_normal_conditional_power_superiority',
        futility_treatment='nonbinding_for_type_I_calibration_but_executed_as_frozen',
        outcome_rule=OUTCOME_RULE,designated_adoption_candidate=DESIGNATED_CANDIDATE,
        designated_candidate_sanity='own_observed_score_strictly_above_50_percent',
        automatic_promotion=False,seed_selection=False,
        precedence=['superiority','harm','maximum_sample','futility','continue'])

def validate_calibration(calibration):
    require(type(calibration) is dict and calibration.get('schema')=='live4096_statistical_qualification_v1',
        'Source-bound statistical qualification required')
    require(calibration.get('status')=='passed' and calibration.get('configuration')==configuration()
        and calibration.get('configuration_sha256')==digest(configuration()),'Exact qualified configuration')
    proof=calibration.get('acceptance',{})
    require(type(proof.get('null_family_simultaneous_upper_max')) in (int,float)
        and math.isfinite(proof['null_family_simultaneous_upper_max'])
        and proof['null_family_simultaneous_upper_max']<=ALPHA
        and proof.get('all_null_directions_pass') is True
        and proof.get('calibration_validation_seeds_disjoint') is True
        and proof.get('production_scalar_vector_agreement') is True,
        'Null and independent implementation qualification passed')
    require(proof.get('power_is_launch_gate') is False,'Power is reported, never tuned or admission-gated')
    return True

def _numerators(pair_scores):
    require(type(pair_scores) in (list,tuple),'Explicit complete-pair score sequence')
    require(len(pair_scores)<=MAX_PAIRS,'No extension beyond1800 pairs')
    result=[]
    for score in pair_scores:
        require(type(score) in (int,float) and math.isfinite(score) and score in SCORES,
            'Each complete pair scores0,.25,.5,.75 or1; booleans are invalid')
        result.append(int(score*4))
    return result


def pair_score(game_scores):
    require(type(game_scores) in (list,tuple) and len(game_scores)==2,'Exactly two swapped-seat games per pair')
    require(all(type(x) in (int,float) and math.isfinite(x) and x in (0.,.5,1.) for x in game_scores),
        'Per-game win/draw/loss credit is1,.5,0')
    return (game_scores[0]+game_scores[1])/2


def _moments(numerators):
    n=len(numerators);total=sum(numerators);square=sum(x*x for x in numerators)
    # Integer sufficient statistics avoid cancellation and ordering-dependent means.
    mean=total/(4*n)
    raw_var=(n*square-total*total)/(16*n*(n-1))
    require(raw_var>=0,'Nonnegative exact sample variance')
    variance=max(raw_var,VARIANCE_FLOOR)
    return mean,raw_var,variance


def _skewness(numerators,variance):
    n=len(numerators);total=sum(numerators);square=sum(x*x for x in numerators);cube=sum(x*x*x for x in numerators)
    # Exact integer numerator for the empirical central third moment.
    third=(n*n*cube-3*n*total*square+2*total**3)/(64*n**3)
    return third,third/(variance**1.5)


def _tail_criticals(n,skewness):
    z=OBF_CONSTANT*math.sqrt(MAX_PAIRS/n)
    heavy=(z**3+z)/(4*(n-1))
    skew_scale=(2*z*z+1)/(6*math.sqrt(n))
    # Only widen the vulnerable side of the first-order studentized-mean
    # Cornish--Fisher correction; never narrow either original OBF tail.
    return z,z+heavy+max(0.,-skewness)*skew_scale,z+heavy+max(0.,skewness)*skew_scale


def _conditional_power(mean,variance,n,threshold,future_score,skewness=0.):
    """Conditional chance of crossing the FINAL boundary under fixed future mean.

    This is a prospective futility approximation, not a posterior probability or
    an assertion that the assumed future score is true. It can only stop work;
    the confidence bound alone authorizes either positive conclusion.
    """
    final_critical=_tail_criticals(MAX_PAIRS,skewness)[1]
    if n==MAX_PAIRS:
        return float(mean-final_critical*math.sqrt(variance/n)>threshold)
    expected_sum=n*mean+(MAX_PAIRS-n)*future_score
    required_sum=MAX_PAIRS*threshold+final_critical*math.sqrt(MAX_PAIRS*variance)
    z=(expected_sum-required_sum)/math.sqrt((MAX_PAIRS-n)*variance)
    return ND.cdf(z)


def _look(numerators):
    n=len(numerators);require(n in LOOKS,'Only a prospectively scheduled complete-pair look')
    mean,raw_var,variance=_moments(numerators)
    third,skewness=_skewness(numerators,variance)
    critical,lower_critical,upper_critical=_tail_criticals(n,skewness)
    se=math.sqrt(variance/n)
    lower,upper=max(0.,mean-lower_critical*se),min(1.,mean+upper_critical*se)
    superior=lower>PLAYER_THRESHOLD;harm=upper<HARM_THRESHOLD
    cp=_conditional_power(mean,variance,n,PLAYER_THRESHOLD,TARGET_SCORE,skewness)
    futile=FUTILITY_MIN_PAIRS<=n<MAX_PAIRS and cp<FUTILITY_THRESHOLD
    if superior:stop,reason,label=True,'superiority','proven_better'
    elif harm:stop,reason,label=True,'harm','proven_worse'
    elif n==MAX_PAIRS:stop,reason,label=True,'maximum_sample','unresolved'
    elif futile:stop,reason,label=True,'futility','unresolved'
    else:stop,reason,label=False,'continue','pending'
    return dict(pairs=n,games=2*n,score=mean,pair_numerator_sum=sum(numerators),
        pair_numerator_square_sum=sum(x*x for x in numerators),sample_pair_variance=raw_var,
        pair_numerator_cube_sum=sum(x*x*x for x in numerators),third_central_moment=third,
        standardized_third_moment=skewness,lower_critical_value=lower_critical,upper_critical_value=upper_critical,
        variance_used=variance,variance_floor_applied=raw_var<VARIANCE_FLOOR,
        critical_value=critical,lower=lower,upper=upper,superiority_pass=superior,harm_pass=harm,
        conditional_power_player=cp,futility_pass=futile,stop=stop,stop_reason=reason,classification=label)


def analyze_pairs(pair_scores,calibration):
    validate_calibration(calibration);nums=_numerators(pair_scores)
    require(len(nums) in LOOKS,'Analysis only at400-game scheduled looks, never extra peeks')
    looks=[]
    for n in LOOKS:
        if n>len(nums):break
        row=_look(nums[:n]);looks.append(row)
        if row['stop']:
            require(n==len(nums),'No games may be added after an earlier frozen stopping decision');break
    last=looks[-1]
    return dict(schema=SCHEMA,status='stop' if last['stop'] else 'continue',
        configuration_sha256=digest(configuration()),calibration_sha256=digest(calibration),
        pair_scores_sha256=digest(list(pair_scores)),pair_numerators=nums,games=len(nums)*2,pairs=len(nums),
        look=last,looks=looks,classification=last['classification'],stop=last['stop'],stop_reason=last['stop_reason'],
        pooled_recipe_superiority=last['superiority_pass'],promotion_requires_full_verification=True,
        automatic_promotion=False,new_games=0,models=0)


def verify_analysis(pair_scores,calibration,reported):
    """Independent rational-moment/erfc path, not a call to the production rule."""
    from fractions import Fraction
    validate_calibration(calibration);nums=_numerators(pair_scores)
    require(type(reported) is dict and reported.get('schema')==SCHEMA,'Sequential report schema')
    require(reported['pair_numerators']==nums and reported['pair_scores_sha256']==digest(list(pair_scores))
        and reported['configuration_sha256']==digest(configuration())
        and reported['calibration_sha256']==digest(calibration),'Exact pairs/configuration/calibration binding')
    require(len(nums) in LOOKS,'Audited only at fixed complete-pair look')
    last=None;count=0
    for n in LOOKS:
        if n>len(nums):break
        count+=1;r=reported['looks'][count-1];x=[Fraction(q,4) for q in nums[:n]];avg=sum(x,Fraction())/n
        raw=sum((v-avg)**2 for v in x)/(n-1);third=sum((v-avg)**3 for v in x)/n
        variance=max(float(raw),.05);se=math.sqrt(variance/n);skew=float(third)/(variance**1.5)
        z=2.18/math.sqrt(n/1800);heavy=(z**3+z)/(4*(n-1));scale=(2*z*z+1)/(6*math.sqrt(n))
        zl=z+heavy+max(0.,-skew)*scale;zu=z+heavy+max(0.,skew)*scale
        lo=max(0.,float(avg)-zl*se);hi=min(1.,float(avg)+zu*se)
        if n==1800:power=float(lo>.5)
        else:
            finalz=2.18+(2.18**3+2.18)/(4*1799)+max(0.,-skew)*(2*2.18**2+1)/(6*math.sqrt(1800))
            needed=1800*.5+finalz*math.sqrt(1800*variance)
            future=n*float(avg)+(1800-n)/(1+10**(-17/400))
            power=.5*math.erfc((needed-future)/math.sqrt(2*(1800-n)*variance))
        expected_numbers=dict(score=float(avg),sample_pair_variance=float(raw),variance_used=variance,
            critical_value=z,lower=lo,upper=hi,third_central_moment=float(third),standardized_third_moment=skew,
            lower_critical_value=zl,upper_critical_value=zu,conditional_power_player=power)
        for key,value in expected_numbers.items():
            require(math.isclose(r[key],value,rel_tol=1e-10,abs_tol=2e-14),'Independent arithmetic: '+key)
        sup=lo>.5;harm=hi<.5;futile=400<=n<1800 and power<.1
        if sup:stop,reason,label=True,'superiority','proven_better'
        elif harm:stop,reason,label=True,'harm','proven_worse'
        elif n==1800:stop,reason,label=True,'maximum_sample','unresolved'
        elif futile:stop,reason,label=True,'futility','unresolved'
        else:stop,reason,label=False,'continue','pending'
        expected=dict(pairs=n,games=2*n,pair_numerator_sum=sum(nums[:n]),
            pair_numerator_square_sum=sum(q*q for q in nums[:n]),pair_numerator_cube_sum=sum(q*q*q for q in nums[:n]),
            variance_floor_applied=float(raw)<.05,superiority_pass=sup,harm_pass=harm,futility_pass=futile,
            stop=stop,stop_reason=reason,classification=label)
        require(all(r[k]==v for k,v in expected.items()),'Independent moments/boundary/stop classification')
        last=r
        if stop:require(n==len(nums),'Independent no-post-stop extension');break
    require(len(reported['looks'])==count and reported['look']==last,'Exact complete interim history')
    require(all(reported[k]==last[k] for k in ('stop','stop_reason','classification'))
        and reported['pooled_recipe_superiority']==last['superiority_pass'],'Top-level exact decision')
    require(reported['status']==('stop' if last['stop'] else 'continue') and reported['games']==2*len(nums)
        and reported['pairs']==len(nums) and reported['promotion_requires_full_verification'] is True
        and reported['automatic_promotion'] is False,'No premature or automatic promotion')
    return dict(status='passed',independent_fraction_moments=True,independent_erfc_tails=True,
        pairs=len(nums),games=len(nums)*2,scheduled_looks=count,models=0,new_games=0,report_sha256=digest(reported))


def elo(score):
    require(type(score) in (int,float) and 0<=score<=1,'Finite score for Elo transformation')
    if score==0:return 'negative_infinity'
    if score==1:return 'positive_infinity'
    return 400*math.log10(score/(1-score))


def descriptive(pair_scores,game_scores):
    from scipy.stats import t
    nums=_numerators(pair_scores);n=len(nums);require(n>=2 and len(game_scores)==n,'Complete descriptive paired sample')
    mean,raw,var=_moments(nums);radius=float(t.ppf(.975,n-1))*math.sqrt(var/n)
    lower,upper=max(0.,mean-radius),min(1.,mean+radius)
    seats=[math.fsum(row[seat] for row in game_scores)/n for seat in (0,1)]
    return dict(pairs=n,games=2*n,score=mean,ci95=[lower,upper],elo=elo(mean),elo_ci95=[elo(lower),elo(upper)],
        interval='ordinary_paired_student_t_descriptive_with_fixed_variance_floor',sample_pair_variance=raw,
        variance_used=var,seats=seats,historical_gates=dict(score_at_least_55=mean>=.55,
        ordinary_lower_above_50=lower>.5,each_seat_at_least_50=all(x>=.5 for x in seats),
        all_pass=mean>=.55 and lower>.5 and all(x>=.5 for x in seats)),
        sequentially_adjusted=False,decision_eligible=False)


PAIR_FIELDS={'pair_index','pair_id','candidate','setup_sha256','game_ids'}

def validate_schedule(schedule):
    require(type(schedule) is list and len(schedule)==MAX_PAIRS,'Full prospective1800-pair schedule')
    pairs=set();setups=set();gameids=set()
    for index,row in enumerate(schedule):
        require(type(row) is dict and set(row)==PAIR_FIELDS,'Exact statistical pair descriptor')
        require(type(row['pair_index']) is int and row['pair_index']==index,'Exact schedule pair index')
        require(row['candidate'] in CANDIDATES and type(row['pair_id']) is str and row['pair_id'],'Fixed candidate and pair id')
        require(type(row['setup_sha256']) is str and len(row['setup_sha256'])==64 and
            set(row['setup_sha256'])<=set('0123456789abcdef'),'Bound setup identity')
        require(type(row['game_ids']) is list and len(row['game_ids'])==2 and
            all(type(x) is str and x for x in row['game_ids']),'Two ordered candidate-seat game identities')
        require(row['pair_id'] not in pairs and row['setup_sha256'] not in setups,'Independent distinct setups across candidates')
        require(len(set(row['game_ids']))==2 and not gameids.intersection(row['game_ids']),'Unique games')
        pairs.add(row['pair_id']);setups.add(row['setup_sha256']);gameids.update(row['game_ids'])
    for start in range(0,MAX_PAIRS,200):
        block=schedule[start:start+200]
        require(all(sum(x['candidate']==candidate for x in block)==100 for candidate in CANDIDATES),'Each scheduled block balances100pairs per candidate')
    return digest(schedule)


def ordered_pairs(schedule,completed,look_pairs):
    validate_schedule(schedule);require(type(look_pairs) is int and look_pairs in LOOKS,'Scheduled look only')
    require(type(completed) is list,'Explicit completed pair records')
    mapping={}
    for row in completed:
        require(type(row) is dict and set(row)==PAIR_FIELDS|{'game_scores'},'Exact completed pair record')
        i=row['pair_index'];require(type(i) is int and 0<=i<MAX_PAIRS and i not in mapping,'Unique completed pair index')
        require({k:row[k] for k in PAIR_FIELDS}==schedule[i],'Completed pair binds exact frozen assignment/setup/games')
        pair_score(row['game_scores']);mapping[i]=row
    require(all(i in mapping for i in range(look_pairs)),'Barrier requires every pair in frozen prefix, not fastest completions')
    return [mapping[i] for i in range(look_pairs)],[mapping[i] for i in sorted(mapping) if i>=look_pairs]


def analyze_ordered(schedule,completed,calibration,look_pairs):
    selected,outside=ordered_pairs(schedule,completed,look_pairs)
    scores=[pair_score(x['game_scores']) for x in selected];decision=analyze_pairs(scores,calibration)
    diagnostics={}
    for candidate in CANDIDATES:
        rows=[x for x in selected if x['candidate']==candidate]
        diagnostics[candidate]=descriptive([pair_score(x['game_scores']) for x in rows],[x['game_scores'] for x in rows])
    pooled=descriptive(scores,[x['game_scores'] for x in selected]);look=decision['look']
    sanity=diagnostics[DESIGNATED_CANDIDATE]['score']>.5
    consideration=look['superiority_pass'] and sanity
    outcome=dict(rule=OUTCOME_RULE,pooled_recipe_proven_better=look['superiority_pass'],
        designated_candidate=DESIGNATED_CANDIDATE,designated_candidate_score=diagnostics[DESIGNATED_CANDIDATE]['score'],
        designated_candidate_sanity_pass=sanity,adoption_consideration_supported=consideration,
        designated_candidate_individually_proven_better=False,user_decision_required=True,
        automatic_promotion=False,reference_remains='EF8A',seed_selection=False,
        unresolved_is_not_equality=True,small_gains_may_remain_unresolved=True)
    return dict(schema='live4096_ordered_analysis_v1',schedule_sha256=digest(schedule),
        completed_records_sha256=digest(completed),selected_pair_ids=[x['pair_id'] for x in selected],
        outside_decision_set_pair_ids=[x['pair_id'] for x in outside],outside_decision_set_scores_used=False,
        decision=decision,per_candidate=diagnostics,pooled_descriptive=pooled,outcome=outcome,
        elo=elo(look['score']),adjusted_elo_interval=[elo(look['lower']),elo(look['upper'])],
        candidate_difference=diagnostics[CANDIDATES[0]]['score']-diagnostics[CANDIDATES[1]]['score'],
        historical_gates_are_descriptive_only=True,new_games=0,models=0)


def verify_ordered(schedule,completed,calibration,look_pairs,reported):
    selected,outside=ordered_pairs(schedule,completed,look_pairs)
    scores=[pair_score(x['game_scores']) for x in selected]
    audit=verify_analysis(scores,calibration,reported['decision'])
    expected=analyze_ordered(schedule,completed,calibration,look_pairs)
    require(reported==expected,'Exact schedule-order/per-seed/seat/outcome report')
    return dict(status='passed',sequential_audit=audit,complete_prefix=True,
        outside_pairs=len(outside),report_sha256=digest(reported),models=0,new_games=0)
