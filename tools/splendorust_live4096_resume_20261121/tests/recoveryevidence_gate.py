"""Negative saved-evidence and qualification-boundary regressions; no models."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from tools.splendorust_live4096_resume_20261121 import common as c,acceptance
from tools.splendorust_live4096_resume_20261121 import recovery_evidence_gate as g


class RecoveryEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.original={'path':'original','bytes':1,'sha256':'a'*64}
        self.prefix={'path':'prefix','bytes':1,'sha256':'b'*64}
        self.complete=dict(status='passed_recovered_saved_verification',freeze=self.original,
            games_reused=208,games_newly_audited=21,game_proofs=[{}]*229,accepted_decisions=12726,
            original_inputs_verified_once=2217,exact_old_identities_absent=87,prefix_audit=self.prefix,
            preserved_budget_failure=[{}],models_run=0,new_games_run=0,original_evidence_untouched=True)
        self.recovery=dict(original_plan=self.original,raw_audit={'raw':1},preservation={'preserve':1})
        self.services=dict(status='passed',original_plan=self.original,raw_audit=self.recovery['raw_audit'],
            preservation=self.recovery['preservation'],service_proofs=[{}, {}, {}, {}],accepted_decisions=12831,
            interrupted_requests=4,clean_old_service_exits_claimed=False,models_run=0,games_run=0)

    def test_recovered_completed_audit_is_explicit(self):
        g.validate_completed_header(self.complete,self.original,self.prefix)
        for field,value in [('status','passed'),('games_reused',229),('games_newly_audited',0),
                            ('game_proofs',[{}]*228),('preserved_budget_failure',[])]:
            bad=deepcopy(self.complete);bad[field]=value
            with self.assertRaises(ValueError):g.validate_completed_header(bad,self.original,self.prefix)

    def test_service_missing_duplicate_scope_or_fake_clean_exit_rejected(self):
        g.validate_service_header(self.services,self.recovery)
        for field,value in [('service_proofs',[{}, {}, {}]),('accepted_decisions',12830),
                            ('interrupted_requests',3),('clean_old_service_exits_claimed',True),('models_run',1)]:
            bad=deepcopy(self.services);bad[field]=value
            with self.assertRaises(ValueError):g.validate_service_header(bad,self.recovery)

    def test_source_partition_includes_all_prefix_moves_once(self):
        records=[dict(source={'path':f'source-{i:05d}'}) for i in range(12831)]
        prefixes=[r['source']['path'] for r in records[-105:]]
        complete=[r['source']['path'] for r in records[:-105]]
        digest=c.digest(complete)
        a=dict(decision_sources_sha256=digest)
        b=dict(completed_sources_sha256=digest,prefix_sources_sha256=c.digest(prefixes))
        mapping,paths=g.validate_source_partition(records,prefixes,a,b)
        self.assertEqual(len(mapping),12831);self.assertEqual(paths,complete)
        bad=deepcopy(records);bad[-1]=bad[-2]
        with self.assertRaises(ValueError):g.validate_source_partition(bad,prefixes,a,b)
        with self.assertRaises(ValueError):g.validate_source_partition(records,prefixes[:-1],a,b)
        with self.assertRaises(ValueError):g.validate_source_partition(records,prefixes,a,dict(b,completed_sources_sha256='0'*64))

    def test_qualification_cannot_spend_interrupted_move_exception(self):
        plan={'phase':'qualification'}
        summary=dict(schema='recovery_qualification_summary_v1',mode='recovery_qualification',plan={'fixture':1},
            original_pending_moves_executed=1,new_scientific_games=0,replayed_completed_games=4,reference='EF8A')
        with patch.object(acceptance,'read_bound',return_value=plan):
            with self.assertRaisesRegex(ValueError,'never consumes'):
                acceptance.verify_recovery_qualification(summary,plan)

    def test_qualification_cannot_replace_whole_games_with_fresh_games(self):
        plan={'phase':'qualification'}
        summary=dict(schema='recovery_qualification_summary_v1',mode='recovery_qualification',plan={'fixture':1},
            original_pending_moves_executed=0,new_scientific_games=4,replayed_completed_games=0,reference='EF8A')
        with patch.object(acceptance,'read_bound',return_value=plan):
            with self.assertRaisesRegex(ValueError,'never consumes'):
                acceptance.verify_recovery_qualification(summary,plan)


if __name__=='__main__':unittest.main()
