"""Additive main freeze for the qualified, unaccepted saved service tail.

The qualified execution package is immutable. This helper retains its main
freeze checks and only supplies the separately qualified service evidence.
It never launches a process, retries a decision, or changes worker inputs.
"""
from copy import deepcopy
from pathlib import Path

from tools.splendorust_live4096_resume2_20261122 import common as c
from tools.splendorust_live4096_resume2_20261122.continuity import validate_contract
from tools.splendorust_live4096_resume2_20261122.preparation import unique
from tools.splendorust_live4096_resume2_20261122.recovery_preparation import (
    source_inventory, evidence_bindings,
)
from tools.splendorust_live4096_resume2_20261122.recovery_evidence_gate import verify_original_evidence
from tools.splendorust_live4096_resume2_20261122.inherited_checkpoints import validate_reuse_scope
from . import audit

DOCUMENT=c.ROOT/'docs/engineering/splendorust_live4096_service_tail_supplement_20261122.md'


def supplement_sources():
    root=Path(__file__).resolve().parent
    return unique([c.artifact(root/name) for name in
        ('__init__.py','audit.py','test_audit.py','freezer.py','test_freezer.py')]+[c.artifact(DOCUMENT)])


def read_bound(item):
    c.verify([item])
    return c.read(c.resolve(item))


def validate_service_evidence(services, raw, recovery, proofs):
    """The only permitted tail is explicit and cannot become an accepted move."""
    c.require(services['status']=='passed' and services['original_plan']==recovery['original_plan']
        and services['raw_audit']==recovery['raw_audit'] and services['preservation']==recovery['preservation']
        and len(services['service_proofs'])==4 and services['accepted_decisions']==8092
        and services['interrupted_requests']==4 and services['clean_old_service_exits_claimed'] is False
        and services['models_run']==services['games_run']==0,
        'Exact fully audited8092 accepted decisions and four unaccepted interruptions')
    c.require(raw['freeze']==recovery['original_plan'] and raw['completed_games']==944
        and raw['accepted_pending_prefix_plies']==92 and len(raw['cases'])==4,
        'Same preserved944 endings and92 accepted prefix decisions')
    c.require(services['unaccepted_pending_forensic_events']==1
        and services['pending_forensic_result_is_not_timed_or_accepted'] is True,
        'Exactly one pending forensic event, without a trusted clock or acceptance')
    case=raw['cases'][0]
    expected=dict(lane=0,game_index=947,ply=13,request_id='request-00001953',
        event='complete_result_before_worker_validation',input=case['input'],
        before_sha256=case['before_sha256'],dispatch_sha256=case['dispatch_sha256'],
        full_service_proof=services['service_proofs'][0],accepted_clock_present=False,
        wire_response_present=False,accepted_decision=False,action_or_result_salvaged=False)
    c.require(services['unaccepted_pending_forensic_tail']==expected,
        'Exact lane0 pending input, dispatch, state, full proof and no salvaged result')
    c.require(len(proofs)==4,'All four supplementary full service proofs are required')
    for (lane,index,ply,pending),case,proof in zip(audit.EXPECTED,raw['cases'],proofs,strict=True):
        c.require((case['lane'],case['game_index'],case['ply'],case['request_id'])==
            (lane,index,ply,f'request-{pending:08d}'),'Unchanged four interrupted boundaries')
        c.require(proof['status']=='passed_interrupted_service_evidence' and proof['lane']==lane
            and proof['accepted_decisions']==pending-2 and len(proof['links'])==pending-1
            and proof['pending_input']==case['input'] and proof['old_clean_exit_claimed'] is False
            and proof['old_end_ownership_snapshot_available'] is False and proof['no_models_run'] is True,
            'Exact accepted service prefix and honest interrupted lifecycle')
        audit.validate_forensic_boundary(proof['forensic'],pending-2,lane)


def qualified_freezer():
    inputs=supplement_sources()
    tests=c.artifact(c.PREP/'service_tail_freezer_tests/result02.json')
    review=c.artifact(c.PREP/'reviews/service_tail_freezer_independent01.json')
    t=read_bound(tests);r=read_bound(review)
    c.require(t['status']=='passed' and t['exit_code']==0 and t['failed']==t['skipped']==0
        and t['passed']>=10 and t['inputs']==inputs and t['models_run']==t['games_run']==0,
        'Passed source-identical additive freezer negative and preservation tests')
    c.require(r['status']=='approved' and r['blocking_findings']==[] and r['inputs']==inputs
        and r['tests']==tests,'Independent review of the exact supplementary freezer and its tests')
    return dict(inputs=inputs,tests=tests,test_record=t,independent_review=review,review_record=r,
        document=c.artifact(DOCUMENT),runtime_or_scientific_change=False)


def supplemental_evidence_bindings():
    recovery=evidence_bindings(require_services=False)
    c.require(recovery['inherited_audit'] is not None,'Qualified prior-checkpoint reuse required before main freeze')
    inherited=read_bound(recovery['inherited_audit'])
    validate_reuse_scope(inherited)
    service_item=c.artifact(c.PREP/'original_services02/audit.json')
    services=read_bound(service_item)
    source=c.artifact(Path(__file__).resolve().parent/'audit.py')
    supplement=audit.qualified_supplement(lambda:None)
    c.require(services['source']==source and services['qualified_supplement']==supplement
        and services['qualification']==supplement['tests']
        and services['independent_review']==supplement['independent_review']
        and services['preserved_failed_attempt']==supplement['failed_attempt']
        and supplement['runtime_or_scientific_change'] is False,
        'Full supplementary audit binds its qualified correction and retained failed attempt')
    tests=read_bound(supplement['tests']);review=read_bound(supplement['independent_review'])
    test_source=c.artifact(Path(__file__).resolve().parent/'test_audit.py')
    c.require(tests['test_source']==review['test_source']==test_source
        and tests['source']==review['source']==source and review['blocking_findings']==[]
        and review['runtime_or_scientific_change'] is False,
        'Actual auditor tests and independent review bind exact separate source and test source')
    raw=read_bound(recovery['raw_audit'])
    proofs=[read_bound(item) for item in services['service_proofs']]
    validate_service_evidence(services,raw,recovery,proofs)
    recovery['service_audit']=service_item
    recovery['supplemental_service_evidence']=dict(
        schema='qualified_unaccepted_service_tail_supplement_v1',
        auditor=supplement,auditor_tests=tests,auditor_review=review,
        service_source=source,freezer=qualified_freezer(),
        unaccepted_pending_forensic_tail=services['unaccepted_pending_forensic_tail'],
        all_original_accepted_response_checks_retained=True,
        qualified_worker_inputs_unchanged=True,runtime_or_scientific_change=False)
    # Recursively bind descriptors inside qualification/review records, including
    # test transcripts and the original failed receipt, without altering them.
    c.verify(list(c.nested_artifacts(recovery['supplemental_service_evidence'])))
    return recovery


def freeze_main():
    # These are the immutable recovery_preparation.freeze_main checks. The sole
    # substitution is supplemental_evidence_bindings() for evidence_bindings(True).
    c.require(not c.PLAN.exists(),'Single-use amended main freeze')
    qualified=c.read(c.QUAL_PLAN);code=source_inventory()
    c.require(c.read(c.resolve(qualified['tests']))['inputs']==code,
        'Main sources exactly match passed qualification tests')
    close=c.read(c.PREP/'qualification_closeout.json')
    c.require(close['status']=='passed' and close['qualification_plan']==c.artifact(c.QUAL_PLAN)
        and close['observer_actually_absent'] is True,
        'Qualification actual observer exit and independent acceptance')
    for identity in close['exact_identities_absent']:
        c.require(not c.exact_alive(identity),'No qualification process remains')
    plan=deepcopy(qualified)
    plan.update(schema='live4096_twice_amended_recovery_freeze_v1',phase='main',frozen_at=c.now(),
        main_launch_authorized=True)
    plan['recovery']=supplemental_evidence_bindings()
    plan['recovery'].update(qualification_completion=close['completion'],
        qualification_observed_exit=close['observed_launcher_exit'],
        qualification_closeout=c.artifact(c.PREP/'qualification_closeout.json'))
    plan['recovery']['pending_original_service_audit']=False
    plan['qualification_freeze']=c.artifact(c.QUAL_PLAN)
    plan['inputs']=unique(plan['inputs']+list(c.nested_artifacts(plan['recovery']))+[plan['qualification_freeze']])
    validate_contract(plan)
    # Default full_services=False reuses the independently authenticated full
    # supplementary service proofs. The frozen all-file preservation gate runs.
    proof=verify_original_evidence(plan)
    c.require(len(proof['original_games'])==944,'All original completed games reusable without replacement')
    c.require(plan['worker_inputs']==qualified['worker_inputs'],'Exact already qualified worker inputs retained')
    c.verify(plan['inputs'])
    return c.save(c.PLAN,plan)


if __name__=='__main__':
    print(c.canonical(freeze_main()))
