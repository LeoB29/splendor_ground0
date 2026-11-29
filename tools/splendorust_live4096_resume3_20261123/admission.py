"""Exact prospective third amendment; no model execution or inferred approval."""
from copy import deepcopy
from . import common as c
from tools.splendorust_live4096_pause_resume_20261122.admission import SCIENCE

FREEZE_SHA='5bca0e8a48c26ab6cd0389bcfe6e0b207a0260bc7b3c532c2a7c6e69830ac785'
ORIGIN=1795218401.973923
MODEL_DEADLINE=ORIGIN+144*3600
TOTAL_DEADLINE=ORIGIN+192*3600
EXPECTED=((0,1542,46,'request-00004704'),(1,1545,11,'request-00004799'),
          (2,1544,20,'request-00004858'),(3,1543,27,'request-00004757'))
RAW=c.PREP/'boundary/boundary01.json'
AUTH_SCHEMA='explicit_third_retry_authorization_v1'

def make_proposal(raw):
    c.require(raw['status']=='original_clock_continuation_blocked' and raw['completed_games']==1542 and
        raw['accepted_pending_prefix_plies']==104 and raw['no_models_or_games_executed'] and
        raw['no_original_evidence_written'],'Saved-only exact third boundary')
    original=c.read(c.ORIGINAL_OUT/'freeze.json');freeze=c.artifact(c.ORIGINAL_OUT/'freeze.json')
    c.require(raw['freeze']==freeze and freeze['sha256']==FREEZE_SHA,'Exact interrupted predecessor')
    cases=[]
    for expected,row in zip(EXPECTED,raw['cases'],strict=True):
        c.require((row['lane'],row['game_index'],row['pending_ply'],row['pending_request_id'])==expected and
            row['original_clock_salvage_available'] is False and row['genuine_timeout_proven'] is False,
            'Only four unknown interrupted decisions, never a proved timeout retry')
        cases.append(dict(lane=row['lane'],game_index=row['game_index'],ply=row['pending_ply'],
            request_id=row['pending_request_id'],model_id=row['model_id'],journal=row['journal'],input=row['input'],
            dispatch_sha256=row['pending_dispatch_sha256'],before_sha256=row['before_sha256'],observer_sha256=row['observer_sha256']))
    previous=c.read(c.resolve(original['recovery']['proposal']))
    tokens=list(previous['prior_four_consumed_retry_tokens'])
    tokens += [c.artifact(p) for p in sorted((c.ORIGINAL_OUT/'retry_tokens').glob('*.json'))]
    c.require(len(tokens)==len({x['path'] for x in tokens})==8,'All eight historical tokens retained')
    c.verify(tokens)
    for item in tokens:
        value=c.read(c.resolve(item))
        c.require(value['consumed_before_dispatch'] is True and value['reusable_after_failure'] is False,
            'Historical retry tokens were consumed and can never be renewed')
    return dict(schema='live4096_third_amendment_proposal_v1',amendment_number=3,
        freeze=freeze,raw_boundary=c.artifact(RAW),pending_cases=cases,
        completed_games_preserved=1542,accepted_pending_prefix_plies=104,
        scientific_commitment=c.digest({k:deepcopy(original[k]) for k in SCIENCE}),
        original_model_utc_deadline=MODEL_DEADLINE,original_total_utc_deadline=TOTAL_DEADLINE,
        fresh_allowance_seconds=120,maximum_new_retries=4,prior_retry_authorization=original['recovery']['authorization'],
        prior_eight_consumed_retry_tokens=tokens,all_prior_attempts_incomplete_preserved=True,
        result_label='thrice_amended_recovered_benchmark',
        raw_tail_exception=dict(lane=0,game_index=1542,accepted_ply=45,request_id='request-00004703',
            missing='final duplicate raw stdout and clock-events record',
            required='Independent agreement of durable accepted packet, original trusted clock, input/link, forensic result and reconstructed ledger',
            no_invented_bytes=True,no_clean_service_exit_claim=True,qualification_required=True))

def expected_authorization(proposal):
    return dict(schema=AUTH_SCHEMA,author='user',explicit_four_new_clock_resets=True,
        proposal_sha256=c.digest(proposal),exact_cases=proposal['pending_cases'],
        fresh_allowance_seconds=120,maximum_new_retries=4,
        qualified_raw_tail_exception=proposal['raw_tail_exception'])

def validate_authorization(proposal,authorization):
    c.require(authorization==expected_authorization(proposal),
        'Explicit approval binds four new clocks and the qualified disclosed raw-tail exception')
    return True

def prepare():
    return c.save(c.PREP/'amendment_proposal.json',make_proposal(c.read(RAW)))

if __name__=='__main__':print(c.canonical(prepare()))
