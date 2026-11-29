"""Exact compatibility of the two qualified retained-handle API definitions."""
import ast,hashlib,inspect,textwrap
from pathlib import Path
from tools.splendorust_cycle2_20261125 import common as c
from tools.splendorust_future_pause_20261122 import service as original
from tools.splendorust_cycle2_collection_20261125_v3 import service as collection
from .outer_custody import JobCustody
from .job_snapshot import RecoveryJobKernel
PINS={'tools/splendorust_future_pause_20261122/service.py': '6463111d62d78bebbe4cb319c7038a2241300ab3759840317c7c607cf03d3003', 'tools/splendorust_cycle2_collection_20261125_v3/service.py': 'e888107e11fcfdc5f81108b5c47be431c7a1d917a7e6895468fb86d1f13814a6', 'tools/splendorust_cycle2_recovery_20261128/job_snapshot.py': '5614e433d54856ace35457caf8fa38664371c8c305ea86472245c93526fbb53e'}


def syntax(value):return ast.dump(ast.parse(textwrap.dedent(inspect.getsource(value))),include_attributes=False)


def verify():
    for path,sha in PINS.items():c.require(hashlib.sha256((c.ROOT/path).read_bytes()).hexdigest()==sha,'Exact previously qualified API source')
    c.require(original.JobKernel.__bases__==collection.JobKernel.__bases__,'Same exact kernel API superclass')
    c.require(syntax(original.JobKernel)==syntax(collection.JobKernel),'Identical qualified kernel accounting, exit and termination methods')
    c.require(syntax(original.JobCustody)==syntax(collection.JobCustody),'Identical retained-handle custody predicates')
    c.require(JobCustody.__bases__==(original.JobCustody,) and set(JobCustody.__dict__)-{'__module__','__doc__'}=={'__init__'},
        'Only explicit default kernel injection; no custody method overrides')
    c.require(RecoveryJobKernel.__bases__==(collection.JobKernel,) and
        set(RecoveryJobKernel.__dict__)-{'__module__','__doc__'}=={'members'},'Only bounded member enumeration differs')
    for name in ('observe','verify_declared','empty_proof','terminate','close'):
        c.require(getattr(JobCustody,name) is getattr(original.JobCustody,name),'Unmodified original custody operation '+name)
    return dict(status='passed_exact_outer_api_bridge',source_items=[c.artifact(c.ROOT/p) for p in PINS],
        adapter=c.artifact(Path(__file__).with_name('outer_custody.py')),
        changed_scope='outer_supervisor_default_member_sampling_only',frozen_inner_workers_unchanged=True,
        model_calls=0,new_games=0,retries=0)
