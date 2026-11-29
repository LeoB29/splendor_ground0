"""Record explicit prospective adoption, without rewriting historical evidence."""
from . import common as c

ACCEPTANCE = c.ROOT / 'outputs/splendorust_live4096_final_audit_20261124_01/worker/result.json'
ACCEPTANCE_SHA = 'cf787e624424a320abe16227c20b85e0b68c12958823fee463b2cc55e6475161'
CLOSEOUT = c.PREP.parent / 'splendorust_phased_verification_preparation_20261124_01/reviews/closeout01.json'
CLOSEOUT_SHA = 'bf779cb593bbe019c65459d5f0812e97dac3427014a22139cb11402575536259'


def make_adoption():
    c.require(c.sha(ACCEPTANCE) == ACCEPTANCE_SHA, 'Accepted recovered scientific proof')
    c.require(c.sha(CLOSEOUT) == CLOSEOUT_SHA, 'Independent completed closeout')
    acceptance, closeout = c.read(ACCEPTANCE), c.read(CLOSEOUT)
    c.require(acceptance['status'] == 'passed' and closeout['approved'] and
              closeout['all_exact_identities_absent'] and not closeout['blocking_findings'],
              'Scientific acceptance and independent closed execution')
    proof = acceptance['payload']
    outcome = proof['outcome']
    c.require(outcome['adoption_consideration_supported'] and
              outcome['designated_candidate'] == 'larger_r0' and
              outcome['designated_candidate_sanity_pass'] and
              outcome['pooled_recipe_proven_better'] and not outcome['seed_selection'],
              'Original prospective adoption criterion')
    c.require(c.sha(c.EXPORT) == '98c0cb03809798401d0536fc55bae1e56b0816e67065e8635ad05ee070691c76',
              'Exact qualified state-only export')
    export = c.read(c.EXPORT)
    c.require(export['model_id'] == 'larger_r0' and export['metadata']['weights_sha256'] == c.WEIGHTS,
              'Predesignated r0 identity')
    descriptors = [export[k] for k in ('checkpoint', 'source_checkpoint', 'source_manifest',
                                     'tensor_manifest', 'source_tensor_manifest', 'model_definition')]
    for item in descriptors:
        c.verify(item)
    c.require(c.sha(c.RESEARCH_PROFILE) == 'c30ef94fc99a0b72ca1c13b9b1ee6a1f7734aee1fc4a24720302a6647848babb',
              'Exact accepted 512-simulation research profile')
    c.require(c.sha(c.ANCHOR) == c.ANCHOR_SHA, 'EF8A permanent anchor unchanged')
    return dict(
        schema='splendor_working_reference_adoption_v1', time=c.now(),
        authorization='User requested adopting larger_r0 and running the next collect/train/test cycle on 25 November 2026.',
        working_reference='larger_r0', data_teacher='larger_r0', weights_sha256=c.WEIGHTS,
        state_export=c.artifact(c.EXPORT), source_checkpoint=export['source_checkpoint'],
        research_profile=c.artifact(c.RESEARCH_PROFILE), permanent_anchor=c.artifact(c.ANCHOR),
        accepted_scientific_proof=c.artifact(ACCEPTANCE), independent_closeout=c.artifact(CLOSEOUT),
        accepted_pooled_score=proof['statistical_stop']['look']['score'],
        accepted_adjusted_interval=[proof['statistical_stop']['look']['lower'],
                                    proof['statistical_stop']['look']['upper']],
        designated_r0_score=outcome['designated_candidate_score'],
        individual_r0_superiority_established=False, best_seed_selection=False,
        prior_benchmark_label=proof['benchmark_label'],
        disclosed_interrupted_move_retries=proof['disclosed_interrupted_move_retries'],
        qualified_logging_exception=proof['qualified_logging_exception'],
        prior_failed_attempts_preserved=True, historical_reference_labels_unchanged=True,
        new_model_promotion_automatic=False, identity=c.IDENTITY,
    )


if __name__ == '__main__':
    print(c.canonical(c.publish(c.ADOPTION, make_adoption())))
