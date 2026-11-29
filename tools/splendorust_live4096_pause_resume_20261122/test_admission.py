"""Model-free counterexamples against the saved four paused decisions."""
from copy import deepcopy
import unittest
from . import admission as a


class SavedPauseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit=a.read(a.PREP/'admission01/boundary_audit.json')
        cls.proposal=a.read(a.PREP/'admission01/amendment_proposal.json')

    def authorization(self, proposal):
        return dict(schema='explicit_second_retry_authorization_v1',author='user',
            explicit_four_new_clock_resets=True,proposal_sha256=a.digest(proposal),
            exact_cases=deepcopy(proposal['pending_cases']),fresh_allowance_seconds=120,maximum_new_retries=4)

    def reject(self, proposal, audit=None):
        with self.assertRaises(ValueError):
            a.admit(proposal,audit or self.audit,self.authorization(proposal),now=self.audit['observed_unix'])

    def test_default_rejects_expired_pending_moves(self):
        with self.assertRaises(ValueError): a.admit(self.proposal,self.audit)

    def test_resume_text_is_not_clock_reset_authority(self):
        with self.assertRaises(ValueError): a.admit(self.proposal,self.audit,{'author':'user','text':'ok resume'})

    def test_exact_synthetic_approval_admits_proposal_only(self):
        result=a.admit(self.proposal,self.audit,self.authorization(self.proposal),now=self.audit['observed_unix'])
        self.assertEqual(result['status'],'exact_proposal_only_admitted')
        self.assertFalse(result['full_execution_qualified']);self.assertFalse(result['launch_authorized'])

    def test_wrong_case_fields_and_duplicate_rejected(self):
        for key in ('game_index','ply','request_id','dispatch_sha256'):
            with self.subTest(key=key):
                proposal=deepcopy(self.proposal);proposal['pending_cases'][0][key]='wrong';self.reject(proposal)
        proposal=deepcopy(self.proposal);proposal['pending_cases'][1]=proposal['pending_cases'][0];self.reject(proposal)

    def test_input_substitution_rejected(self):
        proposal=deepcopy(self.proposal);proposal['pending_cases'][0]['input']['sha256']='0'*64;self.reject(proposal)

    def test_changed_limits_deadlines_and_preservation_rejected(self):
        mutations={'fresh_allowance_seconds':121,'maximum_new_retries':5,'new_attempt_number':3,
            'original_model_utc_deadline':a.MODEL_DEADLINE+1,'original_total_utc_deadline':a.TOTAL_DEADLINE+1,
            'completed_games_preserved':943,'scheduled_game_barrier':200,'original_maximum_games':3602,
            'no_player_rule_schedule_threshold_or_deadline_changes':False,'no_fabricated_timeout_losses':False,
            'no_pause_time_subtraction':False,'preserve_both_previous_attempts':False,
            'full_execution_qualified':True,'launch_authorized':True}
        for key,value in mutations.items():
            with self.subTest(key=key):
                proposal=deepcopy(self.proposal);proposal[key]=value;self.reject(proposal)

    def test_invented_timeout_classification_rejected(self):
        audit=deepcopy(self.audit);audit['no_original_timeout_classification']=False
        self.reject(a.make_proposal(audit),audit)

    def test_expired_original_deadline_rejected(self):
        with self.assertRaises(ValueError):
            a.admit(self.proposal,self.audit,self.authorization(self.proposal),now=a.MODEL_DEADLINE)

    def test_audit_case_and_original_clock_mutation_rejected(self):
        for key,value in [('game_index',948),('original_allowance_seconds',121),('no_durable_timely_response',False)]:
            with self.subTest(key=key):
                audit=deepcopy(self.audit);audit['cases'][0][key]=value;self.reject(a.make_proposal(audit),audit)


if __name__=='__main__': unittest.main()
