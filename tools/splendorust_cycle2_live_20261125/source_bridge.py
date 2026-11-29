"""Mechanical, reviewed bridge to unchanged accepted live decision semantics."""
import ast
import hashlib
from pathlib import Path
from . import common as c

SOURCE=c.ROOT/'tools/splendorust_live4096_resume3_20261123/live/adapters.py'
SOURCE_SHA='3774c7bc3f24d06c81f04a66ed7d2406000bdfd3107829cbd228d5da93f36c04'
ADAPTER_REPLACEMENTS=(
    ('from .. import common as c','from . import common as c'),
    ('from .. import checkpoint','from . import checkpoint'),
    ("LIVE_SCHEMA='live4096_three_network_live_v1'","LIVE_SCHEMA='cycle2_three_network_live_v1'"),
    ('checkpoint.WEIGHTS[model_id]',"manifest['metadata']['weights_sha256']"),
    ("checkpoint.load_training_reference(model_id,boundary=context['boundary'])",
        "checkpoint.load_training_reference(local['model_manifest'],boundary=context['boundary'])"),
    ("purpose='live4096_matched512_or_excluded_correctness_qualification'",
        "purpose='cycle2_matched512_or_excluded_correctness_qualification'"),
    ('def verify_graph_evidence(path,fixtures,*,model_id=None):',
        'def verify_graph_evidence(path,fixtures,*,model_manifest,model_id=None):'),
    ("    require(mid in checkpoint.WEIGHTS and (model_id is None or mid==model_id) and\n        summary['weights_sha256']==checkpoint.WEIGHTS[mid]",
        "    manifest=c.read_bound(model_manifest)\n    require(mid in c.MODEL_IDS and manifest['model_id']==mid and (model_id is None or mid==model_id) and\n        summary['weights_sha256']==manifest['metadata']['weights_sha256']"),
)


def verify():
    c.require(hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SOURCE_SHA,'Unmodified independently qualified source')
    old=SOURCE.read_text();expected=old
    for before,after in ADAPTER_REPLACEMENTS:
        c.require(before in expected,'Every declared bridge substitution has an original source site')
        expected=expected.replace(before,after)
    path=Path(__file__).with_name('adapters.py');actual=path.read_text()
    c.require(actual==expected,'No undeclared decision/qualification/transport changes')
    def functions(text):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body
            if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    originals,current=functions(old),functions(actual)
    exact=sorted(name for name in originals if originals[name]==current[name])
    c.require({'ModelOpponent','pack_result','unpack_result','ordinary','_ordinary','handle','close_context'}<=set(exact),
        'All decision math, full evidence and qualification control remain identical')
    return dict(status='passed',source=c.artifact(SOURCE),candidate=c.artifact(path),
        unchanged_definitions=exact,changes=['model_provenance_namespace','dynamic_committed_tensor_identity',
            'explicit_independent_checkpoint_descriptor','new_descriptive_schema_and_purpose'],
        models_executed=0,new_games=0)
