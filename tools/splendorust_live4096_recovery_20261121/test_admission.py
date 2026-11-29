"""Model-free negative tests for recovery admission and reboot clock mapping."""
from copy import deepcopy
import json
import time
import unittest
from pathlib import Path
from . import admission as a


def fixture():
    cases = []
    for lane, game, ply, request in a.EXPECTED:
        prior = f"request-{int(request.split('-')[1]) - 1:08d}"
        cases.append(dict(lane=lane, game=game, zero_based_ply=ply, request_id=request,
            durable_dispatch=dict(kind='dispatch', data=dict(ply=ply)),
            response_artifacts_present=[], outcome='interrupted_without_completed_response_or_receipt_clock',
            can_resume_without_retry=False, not_a_confirmed_timeout=True,
            wire=dict(last_request_id=prior), clock_events=dict(last_request_id=prior),
            forensic=dict(last_request_id=prior), journal={'fixture':'journal'}, input={'fixture':'input'}))
    return dict(status='passed', original_freeze=dict(sha256=a.FREEZE_SHA), cases=cases)


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.audit = fixture(); self.claim = dict(unix_origin=a.ORIGIN, monotonic_origin=409376.203)
        self.plan = {k: {'unchanged':k} for k in a.SCIENTIFIC_KEYS}
        self.plan['limits'] = dict(model_seconds=144*3600, total_seconds=192*3600)

    def proposal(self):
        return a.amendment(self.plan, self.claim, self.audit,
                           utc_now=a.ORIGIN+50000, monotonic_before=1000)

    def test_four_unanswered_dispatches_block(self):
        self.assertEqual(len(a.validate_cases(self.audit)), 4)
        for row in self.audit['cases']:
            self.assertFalse(a.ordinary_continuation(row)['allowed'])

    def test_wire_only_and_claimed_clock_never_auto_salvage(self):
        row=self.audit['cases'][0]
        row['wire_result']={'winner':0}; row['trusted_clock']={'claimed':True}
        self.assertFalse(a.ordinary_continuation(row)['allowed'])
        row['response_artifacts_present']=['unexpected.json']
        with self.assertRaises(ValueError):a.validate_cases(self.audit)

    def test_wrong_game_ply_request_lane_and_duplicate(self):
        for field,value in [('game','g0000'),('zero_based_ply',32),('request_id','request-00003022'),('lane',3)]:
            bad=deepcopy(self.audit);bad['cases'][0][field]=value
            with self.assertRaises(ValueError):a.validate_cases(bad)
        bad=deepcopy(self.audit);bad['cases'][1]=bad['cases'][0]
        with self.assertRaises(ValueError):a.validate_cases(bad)

    def test_wrong_dispatch_ply_rejected(self):
        self.audit['cases'][0]['durable_dispatch']['data']['ply']=100
        with self.assertRaises(ValueError):a.validate_cases(self.audit)

    def test_postboot_mapping_keeps_original_cutoffs_and_negative_origin(self):
        mapped=a.map_deadlines(self.claim,self.plan['limits'],utc_now=a.ORIGIN+50000,monotonic_before=1000)
        self.assertEqual(mapped['mapped_monotonic_origin'],-49000)
        for kind,hours in [('model',144),('total',192)]:
            self.assertEqual(mapped[kind+'_utc_deadline'],a.ORIGIN+hours*3600)
            self.assertEqual(mapped[kind+'_monotonic_deadline'],1000+hours*3600-50000)

    def test_expired_nonfinite_and_reset_clocks_rejected(self):
        for utc in [a.ORIGIN+144*3600, a.ORIGIN+192*3600, float('nan')]:
            with self.assertRaises(ValueError):a.map_deadlines(self.claim,self.plan['limits'],utc_now=utc,monotonic_before=1)
        with self.assertRaises(ValueError):a.map_deadlines(dict(unix_origin=a.ORIGIN+1),self.plan['limits'],utc_now=a.ORIGIN+2,monotonic_before=1)
        with self.assertRaises(ValueError):a.map_deadlines(self.claim,dict(model_seconds=145*3600,total_seconds=192*3600),utc_now=a.ORIGIN+2,monotonic_before=1)

    def test_proposal_preserves_science_and_original_attempt(self):
        proposal=self.proposal()
        self.assertEqual(proposal['original_scientific_bindings'],{k:self.plan[k] for k in a.SCIENTIFIC_KEYS})
        self.assertEqual(proposal['original_attempt_status'],'incomplete_preserved')
        self.assertEqual(proposal['completed_games_preserved'],229)
        self.assertFalse(proposal['launched'])
        self.assertEqual(len(proposal['eligible_retries']),4)

    def test_no_implicit_permission_or_launch(self):
        proposal=self.proposal()
        for auth in [None, {}, {'explicit_user_launch':True}]:
            with self.assertRaises(ValueError):a.validate_retry_authorization(proposal,auth,[])
        auth=dict(explicit_four_move_retries=True,proposal_sha256=a.digest(proposal),eligible_retries=proposal['eligible_retries'])
        permitted=a.validate_retry_authorization(proposal,auth,[])
        self.assertTrue(permitted['policy_permission']);self.assertFalse(permitted['launch_authorized'])
        with self.assertRaises(ValueError):a.validate_retry_authorization(proposal,auth,[proposal['eligible_retries'][0]])
        auth['proposal_sha256']='0'*64
        with self.assertRaises(ValueError):a.validate_retry_authorization(proposal,auth,[])


if __name__=='__main__':
    started=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromTestCase(AdmissionTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(status='passed' if result.wasSuccessful() else 'failed',tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),elapsed_seconds=time.monotonic()-started,
        models=0,games=0,sources=[a.artifact(Path(a.__file__)),a.artifact(Path(__file__))])
    a.save(a.PREP/'admission/tests01/result.json',report)
    raise SystemExit(0 if result.wasSuccessful() else 1)
