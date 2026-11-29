"""Source-exact reuse of the completed v1 Monte Carlo qualification.

No simulation is rerun and no old result is relabelled as newly generated.
The production decision source must be byte-identical. The simulation source
may differ only in its one output-directory literal, which is not arithmetic.
"""
from pathlib import Path
import argparse
import hashlib
import sys
from . import common as c, sequential as s, statistical_qualification as q

SCHEMA='live4096_statistical_source_reuse_v1'
ORIGINAL_PACKAGE=c.ROOT/'tools/splendorust_live4096_20261120'
ORIGINAL_FREEZE=c.ROOT/'outputs/splendorust_live4096_preparation_20261120_01/qualification_freeze.json'
ORIGINAL_FREEZE_SHA='d1c9b12ced0963e84ecfef864d10817dbdefed6aa3782e91288e583f0326528e'
ORIGINAL_REPORT=c.ROOT/'outputs/splendorust_live4096_preparation_20261120_01/statistics/stats01.json'
ORIGINAL_REPORT_SHA='b1f5c91570d60e3bdb6684a84d76a4515326f1b3fdc4c1022066723c0684aed6'
OLD_OUTPUT=b"OUT=ROOT/'outputs/splendorust_live4096_preparation_20261120_01/statistics'"
NEW_OUTPUT=b"OUT=ROOT/'outputs/splendorust_live4096_preparation_20261120_02/statistics'"


def source_equivalence(old_sequential,new_sequential,old_statistics,new_statistics):
    """Reject even a one-byte scientific change; no AST/whitespace normalization."""
    c.require(old_sequential==new_sequential,'Byte-identical accepted sequential decision source')
    c.require(old_statistics.count(OLD_OUTPUT)==1 and old_statistics.count(NEW_OUTPUT)==0,
        'One original statistical output-directory assignment')
    c.require(new_statistics==old_statistics.replace(OLD_OUTPUT,NEW_OUTPUT),
        'Only the exact single statistical output-directory substitution is allowed')
    return dict(sequential_byte_identical=True,statistical_source_exact_after_output_path_substitution=True,
        sequential_sha256=hashlib.sha256(old_sequential).hexdigest(),
        normalized_statistical_source_sha256=hashlib.sha256(old_statistics).hexdigest(),
        allowed_substitution=dict(original=OLD_OUTPUT.decode(),current=NEW_OUTPUT.decode(),occurrences=1))


def _evidence(boundary=lambda:None):
    boundary();freeze_item=c.artifact(ORIGINAL_FREEZE);report_item=c.artifact(ORIGINAL_REPORT)
    c.require(freeze_item['sha256']==ORIGINAL_FREEZE_SHA and report_item['sha256']==ORIGINAL_REPORT_SHA,
        'Exact immutable accepted v1 qualification and original Monte Carlo report')
    freeze=c.read(ORIGINAL_FREEZE);report=c.read(ORIGINAL_REPORT)
    c.require(freeze['statistical_qualification']==report_item and report['status']=='passed',
        'Completed statistical report was bound in the original accepted qualification freeze')
    c.verify(report['inputs'],boundary)
    original_seq=ORIGINAL_PACKAGE/'sequential.py';original_stats=ORIGINAL_PACKAGE/'statistical_qualification.py'
    current_seq=Path(s.__file__);current_stats=Path(q.__file__)
    originals=[c.artifact(original_seq),c.artifact(original_stats)]
    c.require(all(item in report['inputs'] for item in originals),'Report binds both original arithmetic sources')
    equivalence=source_equivalence(original_seq.read_bytes(),current_seq.read_bytes(),
        original_stats.read_bytes(),current_stats.read_bytes())
    boundary();verified=q.verify_qualification(report)
    c.require(verified['qualification_passed'] is True,'Unchanged v2 checker verifies the complete saved Monte Carlo arithmetic')
    inputs={item['path']:item for item in [freeze_item,report_item,*report['inputs'],
        c.artifact(current_seq),c.artifact(current_stats),c.artifact(__file__)]}
    return dict(schema=SCHEMA,status='passed',original_report=report_item,original_qualification_freeze=freeze_item,
        original_report_relabelled=False,configuration_sha256=s.digest(s.configuration()),
        qualification_plan_sha256=s.digest(q.plan()),source_equivalence=equivalence,
        saved_report_verification=verified,original_acceptance=report['acceptance'],
        corrected_source_receipt=report['corrected_source_receipt'],
        inputs=sorted(inputs.values(),key=lambda x:x['path']),models=0,games=0,
        monte_carlo_paths_generated=0,statistical_boundary_changed=False,
        proof_scope='Same arithmetic and saved finite-grid result; not new simulation or a distribution-free guarantee')


def verify_reuse(receipt,report_item=None,*,boundary=lambda:None):
    """Validate a bridge document (or descriptor), without models or simulations."""
    if set(receipt)=={'path','bytes','sha256'}:
        c.verify([receipt],boundary);receipt=c.read(c.resolve(receipt))
    expected=_evidence(boundary)
    c.require(receipt==expected,'Exact source-reuse bridge and immutable original statistical evidence')
    if report_item is not None:
        c.require(report_item==expected['original_report'],'Freeze keeps the original Monte Carlo report identity')
    c.verify(receipt['inputs'],boundary)
    return dict(status='passed',qualification_passed=True,original_report=expected['original_report'],
        sequential_byte_identical=True,statistical_source_exact_after_output_path_substitution=True,
        original_report_relabelled=False,monte_carlo_paths_generated=0,models=0,games=0)


def prepare(label='reuse01'):
    from tools.future_training_rules_20261021 import verify_runtime_sources
    sources=verify_runtime_sources()
    c.require(type(label) is str and label.isalnum(),'Simple exclusive statistical reuse label')
    c.require(not c.QUAL_PLAN.exists() and not c.PLAN.exists(),'Prospective source bridge before v2 freeze')
    receipt=_evidence()
    c.require(sources==receipt['corrected_source_receipt'],'Unchanged corrected sources at reuse-worker startup')
    verify_reuse(receipt,receipt['original_report'])
    c.require('torch' not in sys.modules,'Statistical reuse is model-free')
    return c.save(c.PREP/'statistics'/(label+'.json'),receipt)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--label',default='reuse01');args=parser.parse_args()
    print(c.canonical(prepare(args.label)))


if __name__=='__main__':main()
