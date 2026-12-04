"""Record the user's prospective adoption of cycle2_r0, without rewriting historical evidence.

Mirrors cycle 1's record (tools/splendorust_cycle2_20261125/adoption.py) in a new versioned
package. It only reads accepted evidence and publishes one new, exclusive receipt in its own
output folder. It starts no collection, training or live play and promotes nothing by itself.
It changes no frozen package, stage, receipt or label.

Run from the repository root (the module needs the root on sys.path):
    python -B -m tools.splendorust_cycle2_adoption_20261204.adoption preview
    python -B -m tools.splendorust_cycle2_adoption_20261204.adoption publish
"""
from collections import defaultdict
import os
from pathlib import Path
import sys

from tools.splendorust_cycle2_20261125 import common as c
from tools.splendorust_future_pause_20261122.receipts import safe_path, _path_parts, _not_link

OUT = c.ROOT / 'outputs/splendorust_cycle2_adoption_20261204_01'
ADOPTION = OUT / 'adoption.json'

LIVE_PREP = c.PREP / 'live_recovery_20261201'
ACCEPTANCE = LIVE_PREP / 'recovery_acceptance_scientific_driver02.json'
ACCEPTANCE_SHA = 'c8bb0b97c742f5e12ce1609bbd1ee05fa3922cc29f6b84ea25235bc54fe4411c'
STAGE_SHA = '1d23f81cb88527d6a3d8715ae982d993ae7692a9ae7148ada963187d9ddbb657'
PLAN_SHA = 'ac2f5cc2b274ee667f8a28b685f767b5fdb02e400e0cf3cf0673c9aa5d376f29'
PREDECESSOR_ADOPTION_SHA = 'd2ea7b068a8810cb57b6c034476a242ac65186b91e379e5c80d60b6da1ad9179'
PREVIOUS_EXPORT_SHA = '98c0cb03809798401d0536fc55bae1e56b0816e67065e8635ad05ee070691c76'

WEIGHTS = 'b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323'
EFFECTIVE = c.PREP / 'live/downstream_c201_01/prepared/effective'
EXPORT = EFFECTIVE / 'checkpoints/cycle2_r0' / WEIGHTS / 'checkpoint_manifest.json'
EXPORT_SHA = 'bbe30d7e7456ca047c81dbfc1a0a980da7d44714e9b436be05f6f23f1fda516b'
RESEARCH_PROFILE = EFFECTIVE / 'profiles/cycle2_r0/research/legacy_p3_q512.json'
RESEARCH_PROFILE_SHA = '1601c2ed3b8f4a9ece8d8a22e624ad5916091a9da535192a7a47d82f311c1dee'
MAIN_CELLS = [LIVE_PREP / 'live_r02/cells' / f'main_{i:02d}' for i in range(5)]

AUTHORIZATION = dict(
    date='2026-12-04',
    words=["let's adopt it"],
    context=('Given after the advisor summarised the accepted cycle-2 live result (pooled 53.875% over '
             '2,000 games against larger_r0, proven_better; designated cycle2_r0 52.2%) and asked whether to '
             'adopt cycle2_r0 as the working reference and data teacher, with EF8A kept as the permanent anchor.'),
    covers='Adoption of cycle2_r0 as working reference and data teacher only.',
    does_not_cover='Any new collection, training, live play or third cycle; those need a separately approved plan.',
)


def _bound_read(item, expected_sha=None):
    c.require(expected_sha is None or item['sha256'] == expected_sha, 'Expected digest: ' + item['path'])
    c.verify(item)
    return c.read(c.resolve(item))


def _accepted_result():
    c.require(c.sha(ACCEPTANCE) == ACCEPTANCE_SHA, 'Accepted recovery live acceptance (R2)')
    accepted = c.read(ACCEPTANCE)
    c.require(accepted['schema'] == 'cycle2_live_recovery_acceptance_v1' and accepted['status'] == 'passed' and
              accepted['retries'] == 0 and accepted['automatic_promotion'] is False and
              accepted['next_cycle_launched'] is False, 'Passed recovery acceptance without promotion or next cycle')
    for key in ('driver_request', 'live'):
        c.verify(accepted[key])
    c.require(accepted['stage']['sha256'] == STAGE_SHA, 'Exact frozen R2 stage')
    c.verify(accepted['stage'])
    result = accepted['scientific_result']
    c.require(result['status'] == 'passed_final_live_science' and result['automatic_promotion'] is False and
              result['designated_candidate'] == 'cycle2_r0' and result['reference'] == 'larger_r0' and
              result['game_count'] == 2000 and result['content_finished']['status'] == 'passed',
              'Final live science passed for designated cycle2_r0 against larger_r0')
    sequential = result['sequential']
    look = sequential['look']
    c.require(sequential['classification'] == 'proven_better' and sequential['stop'] is True and
              sequential['stop_reason'] == 'superiority' and sequential['automatic_promotion'] is False and
              look['superiority_pass'] is True and look['harm_pass'] is False and
              look['games'] == 2000 and look['pairs'] == 1000 and look['lower'] > 0.5,
              'Sequential superiority stop at 2,000 games')
    spec = sequential['specification']
    c.require(spec['designated_candidate'] == 'cycle2_r0' and spec['reference'] == 'larger_r0' and
              spec['statistical_arithmetic_unchanged'] is True and spec['automatic_promotion'] is False,
              'Frozen sequential specification')
    return accepted, result, look


def _seed_scores(result, look):
    scores = defaultdict(list)
    for pair in result['pairs']:
        c.require(pair['score'] in (0.0, 0.25, 0.5, 0.75, 1.0) and len(pair['games']) == 2,
                  'Complete swapped-seat pair')
        scores[pair['candidate']].append(pair['score'])
    c.require(sorted(scores) == ['cycle2_r0', 'cycle2_r1'] and
              all(len(v) == 500 for v in scores.values()), 'Two fixed candidates, 500 pairs each')
    pooled = sum(sum(v) for v in scores.values()) / 1000
    c.require(abs(pooled - look['score']) < 1e-12, 'Pairs reproduce the accepted pooled score')
    return {k: sum(v) / len(v) for k, v in scores.items()}


def _frozen_design(stage):
    plan = _bound_read(stage['plan'], PLAN_SHA)
    live = plan['live']
    original = live['sequential']['original_configuration']
    c.require(live['designated_candidate'] == 'cycle2_r0' and live['reference'] == 'larger_r0' and
              live['new_promotion_requires_user_decision'] is True and plan['no_automatic_third_cycle'] is True and
              live['sequential']['label_map'][original['designated_adoption_candidate']] == 'cycle2_r0' and
              original['designated_candidate_sanity'] == 'own_observed_score_strictly_above_50_percent' and
              original['seed_selection'] is False and original['automatic_promotion'] is False,
              'Prospective adoption rule frozen before the test')
    c.require(plan['adoption']['sha256'] == PREDECESSOR_ADOPTION_SHA, 'Predecessor adoption (larger_r0)')
    c.verify(plan['adoption'])
    c.require(plan['permanent_anchor'] == c.artifact(c.ANCHOR), 'Plan keeps EF8A as permanent anchor')
    c.require(plan['identity'] == c.IDENTITY, 'Corrected two-player rules identity')
    implementation = _bound_read(stage['implementation_plan'])
    c.require(implementation['model_manifests']['cycle2_r0'] == c.artifact(EXPORT) and
              c.sha(EXPORT) == EXPORT_SHA, 'R2 played the exact cycle2_r0 export')
    c.require(implementation['research_profiles']['cycle2_r0']['legacy_p3_q512'] == c.artifact(RESEARCH_PROFILE) and
              c.sha(RESEARCH_PROFILE) == RESEARCH_PROFILE_SHA, 'R2 used the exact cycle2_r0 512-simulation profile')
    return plan, original


def _model():
    export = c.read(EXPORT)
    meta = export['metadata']
    c.require(export['schema'] == 'cycle2_state_only_checkpoint_v1' and export['model_id'] == 'cycle2_r0' and
              export['source_model_id'] == 'cycle2_r0' and export['qualification_only'] is False and
              export['only_model_tensor_bytes'] is True and export['optimizer_or_rng_in_live_state'] is False,
              'Scientific state-only cycle2_r0 export')
    c.require(meta['weights_sha256'] == WEIGHTS and meta['fit_id'] == 'cycle2_r0' and
              meta['parent_weights_sha256'] == c.WEIGHTS and meta['qualification_only'] is False and
              meta['best_seed_selection'] is False and meta['checkpoint_selection'] is False and
              meta['historical_data_relabelled'] is False and meta['training_games'] == 4096 and
              meta['ef8a_historical_anchor_sha256'] == c.ANCHOR_SHA and
              all(meta[k] == v for k, v in c.IDENTITY.items()), 'Predesignated cycle2_r0 identity and lineage')
    c.require(meta['parent_export']['sha256'] == PREVIOUS_EXPORT_SHA and c.sha(c.EXPORT) == PREVIOUS_EXPORT_SHA,
              'Parent is the adopted larger_r0 export')
    for key in ('checkpoint', 'source_checkpoint', 'source_manifest', 'tensor_manifest',
                'source_tensor_manifest', 'model_definition', 'source_commitment'):
        c.verify(export[key])
    for key in ('parent_checkpoint', 'parent_export', 'corpus_acceptance', 'order'):
        c.verify(meta[key])
    profile = c.read(RESEARCH_PROFILE)
    c.require(profile['model_id'] == 'cycle2_r0' and profile['weights_sha256'] == WEIGHTS and
              profile['derived_manifest'] == c.artifact(EXPORT) and
              profile['checkpoint_sha256'] == export['checkpoint']['sha256'] and
              profile['state_only_checkpoint'] == export['checkpoint'] and
              profile['iterations'] == 512 and profile['world_pool'] == 3 and
              profile['complete_budget_seconds'] == 120.0 and profile['internal_budget_seconds'] == 119.0,
              'Exact matched 512-simulation research profile')
    return export


def _played_weights():
    """Every scientific cell's services loaded cycle2_r0 only under the adopted weights digest."""
    seen = {}
    for cell in MAIN_CELLS:
        found = {p.name for p in cell.glob('epoch_*/lane_*/live/services/*/service/models/cycle2_r0/*') if p.is_dir()}
        c.require(found == {WEIGHTS}, 'Live services loaded the adopted cycle2_r0 weights: ' + cell.name)
        seen[cell.name] = sorted(found)
    return seen


def make_adoption():
    accepted, result, look = _accepted_result()
    scores = _seed_scores(result, look)
    stage = c.read(c.resolve(accepted['stage']))
    plan, original = _frozen_design(stage)
    export = _model()
    played = _played_weights()
    sanity = scores['cycle2_r0'] > 0.5
    c.require(sanity, 'Designated candidate sanity: own observed score strictly above 50%')
    c.require(c.sha(c.ANCHOR) == c.ANCHOR_SHA, 'EF8A permanent anchor unchanged')
    recovery = stage['live_recovery']
    return dict(
        schema='splendor_working_reference_adoption_v2', time=c.now(), authorization=AUTHORIZATION,
        working_reference='cycle2_r0', data_teacher='cycle2_r0', weights_sha256=WEIGHTS,
        state_export=c.artifact(EXPORT), model_checkpoint=export['checkpoint'],
        source_checkpoint=export['source_checkpoint'], source_commitment=export['source_commitment'],
        research_profile=c.artifact(RESEARCH_PROFILE), permanent_anchor=c.artifact(c.ANCHOR),
        previous_working_reference=dict(model_id='larger_r0', weights_sha256=c.WEIGHTS,
                                        state_export=c.artifact(c.EXPORT), preserved_unchanged=True,
                                        role_after_adoption='historical_reference_and_parent'),
        predecessor_adoption=plan['adoption'], scientific_plan=stage['plan'],
        live_stage_freeze=accepted['stage'], accepted_scientific_proof=c.artifact(ACCEPTANCE),
        accepted_driver_request=accepted['driver_request'], accepted_observed_driver_exit=accepted['live'],
        accepted_game_count=result['game_count'], accepted_pooled_score=look['score'],
        accepted_adjusted_interval=[look['lower'], look['upper']],
        accepted_classification=result['sequential']['classification'],
        accepted_stop_reason=result['sequential']['stop_reason'],
        designated_candidate='cycle2_r0', designated_r0_score=scores['cycle2_r0'], designated_r0_pairs=500,
        designated_candidate_sanity_rule=original['designated_candidate_sanity'],
        designated_candidate_sanity_pass=sanity,
        designated_candidate_sanity_source=('Computed by this record from the 1,000 accepted pairs; the cycle-2 '
                                            'acceptance output has no separate sanity field.'),
        other_seed_descriptive=dict(model_id='cycle2_r1', score=scores['cycle2_r1'], pairs=500,
                                    used_for_selection=False),
        individual_r0_superiority_established=False, best_seed_selection=False,
        comparison_scope=('Incremental gain over larger_r0 only; not a fresh direct result against EF8A '
                          'or against human players.'),
        live_played_weights_by_cell=played,
        live_test_label='clock_domain_recovery_R2',
        live_recovery_disclosure=dict(
            failed_attempt=recovery['failed_attempt'],
            failed_recovery_attempts=recovery['failed_recovery_attempts'],
            main_games_previously_dispatched=recovery['main_games_previously_dispatched'],
            operational_games_restart_from_ply_zero=recovery['operational_games_restart_from_ply_zero'],
            reserved_schedule_reused_without_redraw=recovery['reserved_schedule_reused_without_redraw'],
            automatic_retries=stage['automatic_retries']),
        collection_recoveries_disclosed=['c137 exact reproduction', 'c157 rerun comparison',
                                         'c201 rerun comparison'],
        prior_failed_attempts_preserved=True, historical_reference_labels_unchanged=True,
        new_model_promotion_automatic=False, next_cycle_authorized=False, identity=c.IDENTITY,
    )


def publish(value):
    """No overwrite; only inside this package's own new output folder; fsynced before it appears."""
    path = ADOPTION.absolute()
    relative = path.relative_to(c.ROOT).as_posix()
    parts = _path_parts(relative)
    c.require(path.is_relative_to(OUT), 'New evidence boundary')
    c.require(not path.exists(), 'Existing evidence is immutable')
    for ancestor in reversed([c.ROOT, *c.ROOT.parents]):
        _not_link(ancestor)
    parent = c.ROOT
    for part in parts[:-1]:
        parent = parent / part
        if not parent.exists():
            parent.mkdir()
        _not_link(parent)
        c.require(parent.is_dir(), 'Real output directory')
    path = safe_path(c.ROOT, relative, existing=False)
    temporary = path.with_name(path.name + '.pending')
    safe_path(c.ROOT, temporary.relative_to(c.ROOT).as_posix(), existing=False)
    with temporary.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(c.canonical(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.rename(temporary, path)  # Windows rename refuses to overwrite an existing destination.
    return c.artifact(path)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'preview'
    c.require(mode in ('preview', 'publish'), 'Mode is preview or publish')
    value = make_adoption()
    if mode == 'publish':
        print(c.canonical(publish(value)))
    else:
        print(c.canonical(value))
