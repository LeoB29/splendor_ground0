"""Original-cutoff, science-binding and read/write separation counterexamples."""
from copy import deepcopy
import unittest
from .. import common as c,continuity as k
from tools.splendorust_live4096_pause_resume_20261122 import admission as a


def saved_plan():
    plan=c.read(c.ORIGINAL_OUT/'freeze.json')
    plan['recovery']=dict(original_plan=c.artifact(c.ORIGINAL_OUT/'freeze.json'),
       original_claim=c.artifact(c.ORIGINAL_OUT/'claim.json'),
       proposal=c.artifact(c.PREP/'admission01/amendment_proposal.json'),
       raw_audit=c.artifact(c.PREP/'admission01/boundary_audit.json'),
       authorization=c.artifact(c.PREP/'four_new_move_authorization.json'),
       label='twice_amended_recovered_benchmark',original_attempt_status='incomplete_preserved',both_prior_attempts_incomplete_preserved=True)
    return plan


class RecoveryClocks(unittest.TestCase):
    def test_saved_scientific_contract_is_identical(self):
        old,claim,proposal,authorization=k.validate_contract(saved_plan())
        self.assertEqual(claim['unix_origin'],a.ORIGIN)
        self.assertEqual(len(proposal['pending_cases']),4)
        self.assertTrue(authorization['explicit_four_new_clock_resets'])

    def test_changed_scientific_fields_fail_closed(self):
        for key in ('design','model_manifests','research_profiles','initials','pair_schedule',
                    'ruleset_id','outcome_rule','placement'):
            with self.subTest(key=key):
                plan=saved_plan();plan[key]={'changed':True}
                with self.assertRaises(ValueError):k.validate_contract(plan)

    def test_original_limits_cannot_expand(self):
        for key in ('model_seconds','total_seconds','process_rss','aggregate_rss','evidence_bytes'):
            plan=saved_plan();plan['limits'][key]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):k.validate_contract(plan)

    def test_new_epoch_preserves_both_cutoffs(self):
        plan=saved_plan();m=k.clock_mapping(plan,monotonic_before=100,utc_now=a.ORIGIN+50000)
        self.assertEqual(m['mapped_monotonic_origin'],-49900)
        claim=dict(unix_origin=a.ORIGIN,monotonic_origin=m['mapped_monotonic_origin'])
        self.assertTrue(k.validate_mapping(m,claim,plan['limits']))
        for kind in ('model','total'):
            self.assertEqual(m[kind+'_utc_deadline'],a.ORIGIN+plan['limits'][kind+'_seconds'])
            self.assertEqual(m[kind+'_monotonic_deadline']-100,m[kind+'_utc_deadline']-(a.ORIGIN+50000))

    def test_preboot_origin_and_extended_mapping_are_rejected(self):
        plan=saved_plan();m=k.clock_mapping(plan,monotonic_before=100,utc_now=a.ORIGIN+50000)
        with self.assertRaises(ValueError):
            k.validate_mapping(m,dict(unix_origin=a.ORIGIN,monotonic_origin=409376.203),plan['limits'])
        for field in ('model_utc_deadline','total_monotonic_deadline','mapped_monotonic_origin'):
            bad=deepcopy(m);bad[field]+=1
            with self.assertRaises(ValueError):
                k.validate_mapping(bad,dict(unix_origin=a.ORIGIN,monotonic_origin=m['mapped_monotonic_origin']),plan['limits'])

    def test_qualification_is_inside_original_model_cutoff(self):
        plan=saved_plan();utc=a.ORIGIN+plan['limits']['model_seconds']-30
        m=k.clock_mapping(plan,qualification=True,monotonic_before=100,utc_now=utc)
        self.assertEqual(m['qualification_monotonic_deadline'],130)
        self.assertEqual(m['qualification_utc_deadline'],a.ORIGIN+plan['limits']['model_seconds'])
        self.assertTrue(k.validate_mapping(m,dict(unix_origin=a.ORIGIN,monotonic_origin=m['mapped_monotonic_origin']),plan['limits']))

    def test_expired_original_model_cutoff_rejects_new_execution(self):
        plan=saved_plan()
        with self.assertRaises(ValueError):
            k.clock_mapping(plan,monotonic_before=100,utc_now=a.ORIGIN+plan['limits']['model_seconds'])

    def test_original_evidence_readable_never_writable(self):
        for path in (c.ORIGINAL_OUT/'claim.json',c.ORIGINAL_PREP/'qualification_freeze.json'):
            self.assertTrue(c.allowed_evidence(path))
            self.assertFalse(c.allowed_output(path))
            with self.assertRaises(ValueError):c._destination(path)


if __name__=='__main__':unittest.main()
