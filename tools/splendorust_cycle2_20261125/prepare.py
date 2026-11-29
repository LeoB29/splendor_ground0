"""Prepare fixed cycle science; this module never starts model work."""
from . import common as c, sequential
from tools.splendorust_cycle2_training_20261125.common import RECIPE, SEEDS, FIT_IDS


def proposal():
    adoption = c.read(c.ADOPTION)
    c.require(adoption['weights_sha256'] == c.WEIGHTS and adoption['working_reference'] == 'larger_r0',
              'Explicit accepted adoption')
    export = c.read(c.EXPORT)
    sources = [c.ROOT/'docs/engineering/future_training_rules_20261021.md',
               c.ROOT/'tools/future_training_rules_20261021.py',
               c.ROOT/'tools/splendorust_live4096_20261120/sequential.py',
               c.ROOT/'docs/strategy/splendorust_second_learning_cycle_20261125.md']
    return dict(
        schema='cycle2_plan_v1', study_id=c.STUDY, identity=c.IDENTITY,
        adoption=c.artifact(c.ADOPTION), permanent_anchor=c.artifact(c.ANCHOR),
        teacher=dict(model_id='larger_r0', weights_sha256=c.WEIGHTS,
                     source_checkpoint=export['source_checkpoint'],
                     export_manifest=c.artifact(c.EXPORT), research_profile=c.artifact(c.RESEARCH_PROFILE),
                     simulations=512, worlds=3, cpuct=.4, depth=64, precision='float32',
                     internal_seconds=119., complete_seconds=120., architecture_unchanged=True),
        collection=dict(training_games=4096, assessment_games=256,
                        assessment_partitions=dict(validation=128, offline=128),
                        lanes=4, fresh_games_only=True, max_plies=2000,
                        timeout_outcome='technical_incompletion_no_training_label',
                        completed_official_terminal_only=True, automatic_retries=0),
        training=dict(games=4096, assessment_games=256, fit_ids=list(FIT_IDS), seeds=list(SEEDS),
                      recipe=RECIPE, parent='larger_r0', update_count='ceil(accepted_eligible_roots/32)',
                      value_target=dict(id='terminal_root_q_mix0837_v1',
                                        formula='(z+0.837*(2*root_value-1))/1.837',
                                        actor_slot=0, opponent_target='negative_actor_target'),
                      policy_target='authenticated_legal_main_search_visit_distribution',
                      holdout_seal='both_final_models_exact_last_update_replays_and_actual_successful_exits',
                      checkpoint_selection=False, best_seed_selection=False,
                      refit_after_assessment=False),
        assessment=dict(models=['larger_r0', 'cycle2_r0', 'cycle2_r1', 'EF8A_anchor'],
                        purpose='descriptive_learning_transfer_not_checkpoint_selection',
                        weighting='equal_game_means', bootstrap_draws=20000,
                        bootstrap_seed=202611251, training_panel_roots_per_game=4,
                        live_launch_selection_gate=False),
        live=dict(reference='larger_r0', candidates=list(FIT_IDS), designated_candidate='cycle2_r0',
                  max_games=3600, games_per_look=400, lanes=4,
                  operational_games=8, paired_swapped_seats=True, timeouts='loss',
                  replay='first_pair_per_candidate_each_block_and_all_operational_games',
                  sequential=sequential.specification(),
                  statistical_qualification=c.artifact(sequential.CALIBRATION),
                  new_promotion_requires_user_decision=True),
        limits=dict(total_seconds=504*3600, model_seconds=456*3600,
                    phase_seconds=dict(qualification=12*3600, collection=216*3600,
                                       training=48*3600, live=168*3600, final_acceptance=48*3600),
                    process_rss=4*c.GiB, aggregate_rss=12*c.GiB, disk_floor=5*c.GiB,
                    evidence_bytes=256*c.GiB, final_reserve=16*c.GiB,
                    forecast_admission=False, available_ram_admission=False,
                    clock_reset_on_resume=False, automatic_move_retries=0),
        source_inputs=[c.artifact(p) for p in sources],
        stage_source_freeze_required=True, independent_review_required=True,
        live_checkpoint_bindings_fixed_after_training_commit=True,
        qualified_pause_resume_required=True, qualified_verification_reuse_required=True,
        retained_full_checks=['corrected_rules', 'targets', 'model_import', 'exact_replays',
                              'wire_and_forensic', 'clocks', 'statistics', 'raw_integrity',
                              'native_ownership', 'actual_exits', 'complete_cleanup'],
        no_automatic_third_cycle=True,
    )


if __name__ == '__main__':
    sequential.calibration()
    print(c.canonical(c.publish(c.PREP/'proposal01.json', proposal())))
