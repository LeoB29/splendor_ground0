"""Cycle-3 global scientific plan (PREP3/cycle/plan.json). Model-free; never starts model work.

Modelled on tools/splendorust_cycle2_20261125/prepare.py proposal() and the accepted cycle-2 plan
outputs/splendorust_cycle2_20261125_01/plan.json (sha256 ac2f5cc2..., bound below and read at build time to copy
the training recipe and the qualified sequential configuration verbatim). The approved cycle-3 plan is the exact
approved bytes of docs/strategy/splendorust_third_learning_cycle_20261204.md (sha256 c7ed5490..., stored under
PREP3/approval/ and verified at build): same recipe, cycle2_r0 as teacher, parent and live reference, two new seeds,
predesignated cycle3_r0, 21-day overall and 19-day model ceilings, 168 h live cap. The current strategy note is bound
at build as the dated decision record only.

Every field that differs from cycle 2's plan is listed in DIFFERENCES with its reason. validate_plan() refuses any
plan whose teacher is not exactly the adopted cycle2_r0 binding of teacher.py, so a same-play (larger_r0) or
qualification teacher can never become the cycle-3 science plan.

CLI (not run during the build; run once after the independent review, before the cycle clock):
    python -B -m tools.splendorust_cycle3_20261206.plan show    prints the proposal, writes nothing
    python -B -m tools.splendorust_cycle3_20261206.plan write   publishes PREP3/cycle/plan.json exclusively
"""
from copy import deepcopy
import sys

from . import common as c
from tools.splendorust_cycle3_collection_20261206 import teacher as t
from tools.splendorust_live4096_20261120 import sequential as qualified

SCHEMA = 'cycle3_plan_v1'
CYCLE2_PLAN = dict(path='outputs/splendorust_cycle2_20261125_01/plan.json', bytes=7531,
                   sha256='ac2f5cc2b274ee667f8a28b685f767b5fdb02e400e0cf3cf0673c9aa5d376f29')
FIT_IDS = ('cycle3_r0', 'cycle3_r1')
SEEDS = (202612061, 202612062)
DESIGNATED = 'cycle3_r0'
REFERENCE = 'cycle2_r0'
COLLECTION_DOMAIN = 'splendorust_cycle3_collection_20261206_v1'
LIVE_DOMAIN = 'splendorust_cycle3_live_20261206_v1'
DAY = 86400
TOTAL_SECONDS, MODEL_SECONDS = 21 * DAY, 19 * DAY
# Verbatim from cycle 2's plan training.recipe (also tools/splendorust_cycle2_training_20261125/common.py RECIPE).
RECIPE = dict(optimizer='AdamW', learning_rate=1e-5, betas=[.9, .999], epsilon=1e-8,
              weight_decay=1e-4, amsgrad=False, foreach=False, fused=False, gradient_norm_cap=1.,
              batch_size=32, passes=1, scope='joint', policy_loss_weight=1., value_loss_weight=1.,
              value_reduction='mean_of_two_signed_outputs', batch_reduction='mean_actual_batch_size_equal_record_weights',
              precision='float32', device='cpu', optimizer_initialization='fresh',
              checkpoint_selection='fixed_final_update_only', order='seeded_hash_permutation_all_eligible_roots_once')
LABEL_MAP = {'larger_r0': 'cycle3_r0', 'larger_r1': 'cycle3_r1'}
CALIBRATION = dict(path='outputs/splendorust_live4096_preparation_20261120_01/statistics/stats01.json', bytes=217923,
                   sha256='b1f5c91570d60e3bdb6684a84d76a4515326f1b3fdc4c1022066723c0684aed6')
STRATEGY = 'docs/strategy/splendorust_third_learning_cycle_20261204.md'
# The approved bytes of STRATEGY, reconstructed exactly and stored under PREP3 (design note 7.6). Only these bytes are
# the approval; STRATEGY itself is bound at build as the dated decision record and may gain dated notes later.
APPROVED_PLAN = dict(path='outputs/splendorust_cycle3_preparation_20261206_01/approval/cycle3_plan_approved_c7ed5490.md',
                     bytes=18810, sha256='c7ed5490dbf8e06c6953e759b25828c6ecdb6b5951db24f3d6fbe4e1a266f6e1')
BOOTSTRAP_SEED = 202612063
APPROVAL_WORDS = 'ok, approve cycle 3 as written'
GO_WORDS = 'Yes, go'
DECISION_DATE = '2026-12-06'
DESIGN_NOTE = 'docs/engineering/splendorust_cycle3_collection_design_20261206.md'
# Re-verified by every stage (validate_stage verifies plan source_inputs through the stage sources), so only immutable
# inputs: the rules policy and guard, the qualified sequential rule and the approved plan bytes. The strategy and design
# notes may gain dated notes during the cycle; they are bound by sha256 at build in the approval block instead.
SOURCE_INPUTS = ('docs/engineering/future_training_rules_20261021.md', 'tools/future_training_rules_20261021.py',
                 'tools/splendorust_live4096_20261120/sequential.py', APPROVED_PLAN['path'])

DIFFERENCES = {
    'schema': 'cycle3_plan_v1: a new document (approval block, explicit parent binding, seed domains)',
    'study_id': 'cycle-3 study identity',
    'adoption': 'the cycle-2 adoption record of cycle2_r0 (0be3dc5a...) replaces the cycle-1 adoption of larger_r0',
    'teacher': 'cycle2_r0 exactly as teacher.py binds it (export bbe30d7e..., source checkpoint 71670d7e..., research '
               'profile 1601c2ed...); same search settings',
    'collection.seed_domain': 'new: binds the collection seed domain the reservation reserves',
    'training.fit_ids': 'cycle3_r0, cycle3_r1',
    'training.seeds': '202612061, 202612062 (approved: two new seeds registered before collection)',
    'training.parent': 'cycle2_r0',
    'training.parent_weights_sha256 / parent_export / parent_source_checkpoint / initialization':
        'new: the parent is bound by exact weights and export instead of by name only',
    'assessment.models': 'cycle2_r0, cycle3_r0, cycle3_r1, EF8A_anchor',
    'assessment.bootstrap_seed': '202612063: a new cycle takes a new seed, like the training seeds (cycle 2 used '
                                 '202611251)',
    'live.reference / candidates / designated_candidate': 'cycle2_r0 against cycle3_r0/cycle3_r1; cycle3_r0 '
                                                          'predesignated',
    'live.seed_domain': 'new: binds the live seed domain the reservation reserves',
    'live.sequential.label_map / reference / designated_candidate': 'rebinding of the unchanged qualified rule',
    'source_inputs': 'the approved cycle-3 plan bytes replace the cycle-2 strategy note; the current strategy note '
                     'and the design note are bound in the approval block at build, not re-verified by every stage, '
                     'because they may gain dated notes during the cycle',
    'approval': 'new: the exact approved plan bytes (verified at build), the dated decision record, the collection go '
                'and the design note (the adoption record does not authorize new collection)',
    'no_automatic_fourth_cycle': 'replaces no_automatic_third_cycle',
}


def expected_teacher():
    return dict(model_id=t.MODEL_ID, weights_sha256=t.WEIGHTS, source_checkpoint=dict(t.SOURCE_CHECKPOINT),
                export_manifest=dict(t.STATE_EXPORT), research_profile=dict(t.RESEARCH_PROFILE),
                simulations=512, worlds=3, cpuct=.4, depth=64, precision='float32',
                internal_seconds=119., complete_seconds=120., architecture_unchanged=True)


def sequential_specification():
    return dict(schema='cycle2_sequential_rebinding_v1', original_configuration=qualified.configuration(),
                label_map=dict(LABEL_MAP), reference=REFERENCE, designated_candidate=DESIGNATED,
                automatic_promotion=False, matched_search=dict(simulations=512, worlds=3, complete_seconds=120.),
                statistical_arithmetic_unchanged=True, fresh_disjoint_setups_per_candidate=True)


def _bound(item):
    c.require(c.artifact(c.ROOT / item['path']) == item, 'Exact bound input: ' + item['path'])
    return c.read(c.ROOT / item['path'])


def proposal():
    from tools import future_training_rules_20261021 as guard
    adoption = t.check_adoption()
    cycle2 = _bound(CYCLE2_PLAN)
    c.require(cycle2['training']['recipe'] == RECIPE, 'Training recipe verbatim from the cycle-2 plan')
    c.require(cycle2['live']['sequential']['original_configuration'] == qualified.configuration(),
              'Unchanged qualified sequential configuration')
    _bound(CALIBRATION)
    for item in (t.STATE_EXPORT, t.SOURCE_CHECKPOINT, t.RESEARCH_PROFILE):
        c.require(c.artifact(c.ROOT / item['path']) == item, 'Exact teacher artifact ' + item['path'])
    approved = c.artifact(c.ROOT / APPROVED_PLAN['path'])
    c.require(approved == APPROVED_PLAN, 'Exact approved cycle-3 plan bytes')
    plan = dict(
        schema=SCHEMA, study_id=c.STUDY,
        identity=dict(ruleset_id=guard.RULESET_ID, catalogue_sha256=guard.CATALOGUE_SHA256,
                      turn_contract=guard.TURN_CONTRACT, origin='generated_under_declared_rules'),
        adoption=c.artifact(c.ADOPTION), permanent_anchor=c.artifact(c.ANCHOR),
        teacher=expected_teacher(),
        collection=dict(deepcopy(cycle2['collection']), seed_domain=COLLECTION_DOMAIN),
        training=dict(games=4096, assessment_games=256, fit_ids=list(FIT_IDS), seeds=list(SEEDS),
                      recipe=deepcopy(RECIPE), parent=REFERENCE, parent_weights_sha256=t.WEIGHTS,
                      parent_export=dict(t.STATE_EXPORT), parent_source_checkpoint=dict(t.SOURCE_CHECKPOINT),
                      initialization='adopted_cycle2_r0_model_only_fresh_AdamW_and_seeded_RNG',
                      update_count='ceil(accepted_eligible_roots/32)',
                      value_target=deepcopy(cycle2['training']['value_target']),
                      policy_target=cycle2['training']['policy_target'],
                      holdout_seal=cycle2['training']['holdout_seal'],
                      checkpoint_selection=False, best_seed_selection=False, refit_after_assessment=False),
        assessment=dict(deepcopy(cycle2['assessment']), models=[REFERENCE, *FIT_IDS, 'EF8A_anchor'],
                        bootstrap_seed=BOOTSTRAP_SEED),
        live=dict(deepcopy(cycle2['live']), reference=REFERENCE, candidates=list(FIT_IDS),
                  designated_candidate=DESIGNATED, seed_domain=LIVE_DOMAIN,
                  sequential=sequential_specification(), statistical_qualification=dict(CALIBRATION)),
        limits=deepcopy(cycle2['limits']),
        source_inputs=[c.artifact(c.ROOT / p) for p in SOURCE_INPUTS],
        approval=dict(
            schema='cycle3_approval_binding_v1',
            approved_plan=dict(APPROVED_PLAN, words=APPROVAL_WORDS, date=DECISION_DATE,
                               given='check-overhead session, relayed and confirmed in its transcript'),
            approved_text_verified_at_build=approved == APPROVED_PLAN,
            decision_record=dict(c.artifact(c.ROOT / STRATEGY), date=DECISION_DATE,
                                 role='dated decision record bound at build; it may change later; only approved_plan '
                                      'is the approval'),
            collection_plan_go=dict(words=GO_WORDS, date=DECISION_DATE, scope='the cycle-3 collection plan'),
            design_note=c.artifact(c.ROOT / DESIGN_NOTE),
            adoption_authorization=deepcopy(adoption['authorization']),
            adoption_authorizes_new_collection=False,
            does_not_cover=['launch without independent review and source freeze of each stage',
                            'adoption of any cycle-3 model (needs a proven result and the user\'s explicit yes)']),
        stage_source_freeze_required=True, independent_review_required=True,
        live_checkpoint_bindings_fixed_after_training_commit=True,
        qualified_pause_resume_required=True, qualified_verification_reuse_required=True,
        retained_full_checks=list(cycle2['retained_full_checks']),
        no_automatic_fourth_cycle=True,
    )
    return validate_plan(plan)


def validate_plan(plan):
    from tools import future_training_rules_20261021 as guard
    c.require(type(plan) is dict and plan.get('teacher') == expected_teacher(),
              'Exact adopted cycle2_r0 teacher binding (refuses same-play and qualification teachers)')
    c.require(plan['schema'] == SCHEMA and plan['study_id'] == c.STUDY, 'Cycle-3 plan identity')
    c.require(plan['identity'] == dict(ruleset_id=guard.RULESET_ID, catalogue_sha256=guard.CATALOGUE_SHA256,
                                       turn_contract=guard.TURN_CONTRACT, origin='generated_under_declared_rules'),
              'Corrected-rules identity')
    c.require(plan['adoption'] == t.ADOPTION, 'Exact cycle2_r0 adoption record')
    training = plan['training']
    c.require(training['fit_ids'] == list(FIT_IDS) and training['seeds'] == list(SEEDS)
              and training['recipe'] == RECIPE and training['recipe']['optimizer_initialization'] == 'fresh'
              and training['parent'] == REFERENCE and training['parent_weights_sha256'] == t.WEIGHTS
              and training['parent_export'] == t.STATE_EXPORT and training['parent_source_checkpoint'] == t.SOURCE_CHECKPOINT
              and training['games'] == 4096 and training['assessment_games'] == 256
              and training['checkpoint_selection'] is False and training['best_seed_selection'] is False
              and training['refit_after_assessment'] is False, 'Fixed two-seed one-pass recipe from cycle2_r0')
    c.require(plan['assessment']['bootstrap_seed'] == BOOTSTRAP_SEED and BOOTSTRAP_SEED not in SEEDS,
              'New cycle-3 assessment bootstrap seed')
    collection = plan['collection']
    c.require(collection['training_games'] == 4096 and collection['assessment_games'] == 256
              and collection['lanes'] == 4 and collection['seed_domain'] == COLLECTION_DOMAIN
              and collection['automatic_retries'] == 0, 'Fixed fresh collection')
    live = plan['live']
    c.require(live['reference'] == REFERENCE and live['candidates'] == list(FIT_IDS)
              and live['designated_candidate'] == DESIGNATED and live['seed_domain'] == LIVE_DOMAIN
              and live['max_games'] == 3600 and live['games_per_look'] == 400 and live['timeouts'] == 'loss'
              and live['sequential'] == sequential_specification() and live['statistical_qualification'] == CALIBRATION,
              'Fixed live test against cycle2_r0')
    limits = plan['limits']
    c.require(limits['total_seconds'] == TOTAL_SECONDS and limits['model_seconds'] == MODEL_SECONDS
              and limits['phase_seconds']['live'] == 168 * 3600 and limits['clock_reset_on_resume'] is False
              and limits['automatic_move_retries'] == 0, '21-day overall, 19-day model and 168 h live ceilings')
    approval = plan['approval']
    c.require(approval['approved_plan'] == dict(APPROVED_PLAN, words=APPROVAL_WORDS, date=DECISION_DATE,
                                                given='check-overhead session, relayed and confirmed in its transcript')
              and approval['collection_plan_go']['words'] == GO_WORDS
              and approval['design_note']['path'] == DESIGN_NOTE
              and approval['approved_text_verified_at_build'] is True
              and approval['decision_record']['path'] == STRATEGY
              and approval['adoption_authorizes_new_collection'] is False, 'Explicit cycle-3 approval binding')
    paths = [x['path'] for x in plan['source_inputs']]
    c.require(paths == list(SOURCE_INPUTS), 'Exact source inputs')
    c.require(plan['no_automatic_fourth_cycle'] is True and plan['independent_review_required'] is True
              and plan['stage_source_freeze_required'] is True, 'No automatic continuation; review and freeze first')
    return plan


def write():
    c.require(not c.PLAN.exists(), 'The cycle-3 plan is written once')
    return c.publish(c.PLAN, proposal())


def main(argv):
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()
    if argv == ['show']:
        print(c.canonical(proposal()))
        return 0
    if argv == ['write']:
        print(c.canonical(write()))
        return 0
    print('usage: python -B -m tools.splendorust_cycle3_20261206.plan show|write', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
