"""Exact original study contract, four authorized exceptions and reboot clocks."""
from copy import deepcopy
import math
import time
from . import common as c
from tools.splendorust_live4096_pause_resume_20261122 import admission as a
from tools.splendorust_live4096_recovery_20261121.admission import map_deadlines

QUALIFICATION_STAGE_SECONDS=4*3600


def original_plan(plan):
    item=plan['recovery']['original_plan'];c.verify([item])
    c.require(c.resolve(item)==c.ORIGINAL_OUT/'freeze.json' and item['sha256']==a.FREEZE_SHA,
              'Recovery binds exact preserved original attempt')
    return c.read(c.resolve(item))


def validate_contract(plan):
    original=original_plan(plan)
    for key in a.SCIENCE:
        c.require(plan[key]==original[key],'Unchanged original scientific field: '+key)
    c.require(plan['limits']==original['limits'],'Original study limits unchanged')
    c.require(plan['console_executable']==original['console_executable'], 'Original console pin unchanged')
    claim_item=plan['recovery']['original_claim'];c.verify([claim_item])
    old_claim=c.read(c.resolve(claim_item))
    c.require(c.resolve(claim_item)==c.ORIGINAL_OUT/'claim.json' and old_claim['plan']==plan['recovery']['original_plan']
              and old_claim['unix_origin']==a.ORIGIN,'Original absolute clock and claim')
    c.require(not c.exact_alive(old_claim['identity']),'Original owner cannot coexist with recovery')
    proposal_item=plan['recovery']['proposal'];authorization_item=plan['recovery']['authorization']
    c.verify([proposal_item,authorization_item])
    proposal=c.read(c.resolve(proposal_item));authorization=c.read(c.resolve(authorization_item))
    raw_item=plan['recovery']['raw_audit'];c.verify([raw_item]);raw=c.read(c.resolve(raw_item))
    c.require(proposal==a.make_proposal(raw),'Exact separately approved second amendment')
    c.require(authorization==dict(schema='explicit_second_retry_authorization_v1',author='user',
        explicit_four_new_clock_resets=True,proposal_sha256=a.digest(proposal),exact_cases=proposal['pending_cases'],
        fresh_allowance_seconds=120,maximum_new_retries=4),'Four exact new exceptions explicitly approved')
    c.require(proposal['freeze']==plan['recovery']['original_plan'] and
        proposal['scientific_commitment']==a.digest({k:deepcopy(original[k]) for k in a.SCIENCE}) and
        proposal['original_model_utc_deadline']==a.ORIGIN+original['limits']['model_seconds'] and
        proposal['original_total_utc_deadline']==a.ORIGIN+original['limits']['total_seconds'],
        'Authorized proposal binds unchanged players, rules, sample, criteria and absolute deadlines')
    c.require(plan['recovery']['label']=='twice_amended_recovered_benchmark' and
        plan['recovery']['original_attempt_status']=='incomplete_preserved' and
        plan['recovery']['both_prior_attempts_incomplete_preserved'] is True,
        'Both prior incompletions and second amended status explicit')
    return original,old_claim,proposal,authorization


def clock_mapping(plan,*,qualification=False,monotonic_before=None,utc_now=None):
    _,old_claim,_,_=validate_contract(plan)
    before=time.monotonic() if monotonic_before is None else monotonic_before
    utc=time.time() if utc_now is None else utc_now
    mapping=map_deadlines(old_claim,plan['limits'],utc_now=utc,monotonic_before=before)
    mapping['qualification']=bool(qualification)
    if qualification:
        mapping['qualification_monotonic_deadline']=min(before+QUALIFICATION_STAGE_SECONDS,mapping['model_monotonic_deadline'])
        mapping['qualification_utc_deadline']=min(utc+QUALIFICATION_STAGE_SECONDS,mapping['model_utc_deadline'])
    return mapping


def validate_mapping(mapping,claim,limits):
    c.require(claim['unix_origin']==a.ORIGIN,'Original UTC origin retained after reboot')
    expected=map_deadlines(dict(unix_origin=a.ORIGIN),limits,
                            utc_now=mapping['utc_anchor'],monotonic_before=mapping['monotonic_anchor_before'])
    for key,value in expected.items():
        c.require(mapping[key]==value,'Exact conservative reboot clock mapping: '+key)
    c.require(claim['monotonic_origin']==mapping['mapped_monotonic_origin'],
              'Mapped monotonic origin, never original preboot epoch')
    if mapping['qualification']:
        c.require(mapping['qualification_monotonic_deadline']==min(mapping['monotonic_anchor_before']+QUALIFICATION_STAGE_SECONDS,mapping['model_monotonic_deadline'])
          and mapping['qualification_utc_deadline']==min(mapping['utc_anchor']+QUALIFICATION_STAGE_SECONDS,mapping['model_utc_deadline']),
          'Qualification bound is within the original model cutoff')
    return True


def check_qualification_deadline(mapping):
    if mapping.get('qualification'):
        c.require(time.monotonic()<mapping['qualification_monotonic_deadline'] and
                  time.time()<mapping['qualification_utc_deadline'],'Bounded recovery qualification expired')


def launch_authorized(plan,authorization,path):
    validate_contract(plan)
    c.require(authorization is not None and authorization.get('explicit_user_launch') is True
              and authorization.get('qualified_recovery') is True and authorization.get('plan')==c.artifact(path)
              and authorization.get('four_move_authorization')==plan['recovery']['authorization'],
              'Conditional recovery launch and explicit four-move exception bind this freeze')
    c.verify([plan['recovery']['qualification_observed_exit'],plan['recovery']['qualification_completion']])
    exited=c.read(c.resolve(plan['recovery']['qualification_observed_exit']))
    c.require(exited['status']=='passed' and exited['actual_launcher_exit']==0 and exited['exact_launcher_absent'],
              'Recovery qualification actually completed and exited')
    return True
