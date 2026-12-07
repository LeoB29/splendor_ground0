"""Exact source bridges for qualified stream reuse and trusted receipt clock."""
import ast,hashlib,inspect,textwrap
from pathlib import Path
from . import common as c

SPOOL_SOURCE='tools/splendorust_phased_verification_20261124/service.py'
SPOOL_SHA='12667a449d3cc70d6bbdef7fe412eec4b31c0b5b7cf3a467e4741eefb12c19e3'
CLOCK_SOURCE='tools/local_player_qualification_128/clock.py'
CLOCK_SHA='4051d78d01888208996eeddf6818a90a467b0662d7abc2d8cc61669aef081d05'
ADMISSION_CHECKS="""   c.require(link['timeout']==expected_timeout,'Only prospective complete clock allowance')
   if inp.get('admission') is not None:
    c.require(raw.get('admission')==inp['admission'] and raw['admission']['decision_seconds']==120.,'Complete original admission binding')
    if raw['status']=='ok':
     c.require(raw['received_perf_counter_ns']/1e9<=inp['admission']['deadline_monotonic'] and
      raw['received_utc']<=inp['admission']['deadline_utc'],'Both original admitted complete clocks retained')
   else:c.require(exit['role']=='qualification' or ordinal==1,'Every actual game/replay decision carries original admission')"""


def verify_spool():
    original=c.ROOT/SPOOL_SOURCE;c.require(c.sha(original)==SPOOL_SHA,'Frozen qualified spool/checker source')
    text=original.read_text()
    changes=[
        ('from tools.splendorust_live4096_resume3_20261123 import common as c','from . import common as c'),
        ('from tools.splendorust_live4096_resume3_20261123.live import (','from . import ('),
        ("c.ROOT / 'outputs/splendorust_phased_verification_preparation_20261124_01/spools'","c.PREP / 'spools'"),
        ('qualification.checkpoint.WEIGHTS[model]',"plan['model_weights'][model]"),
        ("qualification.checkpoint.WEIGHTS[request['model_id']]","model_weights[request['model_id']]"),
        ("qualification.verify_graph_evidence(folder/'service',fixtures)","qualification.verify_graph_evidence(folder/'service',fixtures,plan)"),
        ('shared_manifest=None,shared_context=None):','shared_manifest=None,shared_context=None,model_weights):'),
        ("shared_manifest=exit['shared_records'],shared_context=shared_context)","shared_manifest=exit['shared_records'],shared_context=shared_context,model_weights=plan['model_weights'])"),
        ("   c.require(link['timeout']==expected_timeout,'Only prospective complete clock allowance')",ADMISSION_CHECKS),
        ('from tools.splendorust_live4096_resume3_20261123.live.adapters import unpack_result,LIVE_SCHEMA,PACK_SCHEMA','from .adapters import unpack_result,LIVE_SCHEMA,PACK_SCHEMA'),
        ('from tools.splendorust_live4096_resume3_20261123.live.verifier import classify_deadline','from .verifier import classify_deadline'),
        ("('forensic_summary.json','service_exit.json','failure.json','decision_timeout.json'):","('forensic_summary.json','service_exit.json','failure.json','decision_timeout.json','native_clean_exit.json'):"),
        ("  readiness=c.read(c.resolve(exit['initialization']))['result'];runtime=c.read(c.resolve(exit['runtime']))",
            "  readiness=c.read(c.resolve(exit['initialization']))['result'];runtime=c.read(c.resolve(exit['runtime']))\n  original.verify_native_exit(folder,exit,runtime)"),
    ]
    for before,after in changes:
        c.require(before in text,'Declared spool source site remains present');text=text.replace(before,after)
    candidate=Path(__file__).with_name('service_audit.py')
    c.require(candidate.read_text()==text,'No undeclared removal or weakening of any original stream/forensic/ownership predicate')
    return dict(status='passed',original=c.artifact(original),candidate=c.artifact(candidate),
        changed_scopes=['namespace','dynamic_model_identity','original_admission_checks_added','native_EOF_exit_check_added'],
        original_spool_limits_and_predicates_unchanged=True)


def _syntax(source):return ast.dump(ast.parse(textwrap.dedent(source)),include_attributes=False)


def verify_clock():
    from .clock import AdmittedPersistentWorker
    from tools.local_player_qualification_128.clock import PersistentWorker
    source=c.ROOT/CLOCK_SOURCE;c.require(c.sha(source)==CLOCK_SHA,'Frozen original complete-response clock')
    request=inspect.getsource(PersistentWorker.request)
    changes=[
        ('def request(self, payload, timeout_seconds, validate=None):','def request(self, payload, timeout_seconds, validate=None, *, admission=None):'),
        ('            started = time.perf_counter_ns()',
            '            self._admitted_token = deepcopy(admission)\n            started = time.perf_counter_ns() if admission is None else admitted_start(admission, timeout_seconds)'),
        ('"payload": payload}', '"payload": payload, **({"admission": admission} if admission is not None else {})}'),
        ('            self._lock.release()','            self._admitted_token = None\n            self._lock.release()'),
    ]
    for before,after in changes:
        c.require(before in request,'Declared original request-clock site');request=request.replace(before,after)
    c.require(_syntax(request)==_syntax(inspect.getsource(AdmittedPersistentWorker.request)),
        'Every original request lock, send, framing, failure and close predicate preserved')
    reader=inspect.getsource(PersistentWorker._stdout_reader)
    before='                received = time.perf_counter_ns()  # Trusted receipt, before decoding or validation.'
    after=before+'''\n                received_utc = time.time()
                if len(self._arrival_utc) >= 128:
                    self._failure = "message_flood"
                    return
                self._arrival_utc[received] = received_utc'''
    c.require(before in reader,'Original trusted receipt stamp')
    c.require(_syntax(reader.replace(before,after))==_syntax(inspect.getsource(AdmittedPersistentWorker._stdout_reader)),
        'Original complete-line arrival before decode/log preserved; bounded UTC evidence added')
    c.require(AdmittedPersistentWorker._receive.__code__.co_names.count('super')==1,'Receive calls the original clock once')
    return dict(status='passed',original=c.artifact(source),candidate=c.artifact(Path(__file__).with_name('clock.py')),
        original_receive_loop_unchanged=True,original_request_predicates_preserved=True,clock_reset_permitted=False)


def verify():return dict(status='passed',spool=verify_spool(),clock=verify_clock(),models=0,games=0)
