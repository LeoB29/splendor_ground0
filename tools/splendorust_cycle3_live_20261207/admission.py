"""Admission of the accepted cycle-3 training result for the live stage (new module, 7 Dec 2026).

Inputs (written after training; none exist yet):
- the training self-check PREP3/training/training_check.json, written by GL3 `cli accept`
  (schema cycle3_training_scientific_self_check_v1; tools/splendorust_cycle3_training_stage_20261206/cli.py accept());
- the independent training closeout PREP3/reviews/training_scientific_closeout01.json, the path the self-check names in
  `independent_closeout_required`. GL3 leaves its fields to the live designers (training runbook: "The live stage is
  designed separately"); they are fixed here (closeout_template) and printed by `cli closeout-template`.

admit() re-derives everything before it writes PREP3/live/admission01/admission.json: the self-check's fields and
flags, the training driver's actual exit through the frozen R3 launcher (operation 'training', status passed, the same
commitment), the commitment through TR3 seal.validate_commitment (cycle3_r0 then cycle3_r1, the same weights and
checkpoints as the self-check), and the closeout binding of this exact self-check, driver exit and commitment.
check() re-derives an admission record exactly (every later step calls it).
"""
from tools.splendorust_cycle3_20261206 import common as c

CHECK = 'training/training_check.json'                          # relative to PREP3
CLOSEOUT = 'reviews/training_scientific_closeout01.json'         # relative to PREP3
DESTINATION = 'live/admission01/admission.json'                  # relative to PREP3
CHECK_SCHEMA = 'cycle3_training_scientific_self_check_v1'
CLOSEOUT_SCHEMA = 'cycle3_training_closeout_v1'
SCHEMA = 'cycle3_live_training_admission_v1'
FIT_IDS = ['cycle3_r0', 'cycle3_r1']
CHECK_FLAGS = dict(status='passed', models_fixed=2, checkpoint_selection=False, best_seed_selection=False,
                   automatic_promotion=False, all_exact_owned_and_observer_absent=True)


def prep(relative):
    return (c.PREP / relative).relative_to(c.ROOT).as_posix()


def read_bound(item):
    c.verify(item)
    return c.read(c.resolve(item))


def closeout_template(check_item, check):
    return dict(destination=check['independent_closeout_required'], required=dict(
        schema=CLOSEOUT_SCHEMA, status='passed', approved=True, blocking_findings=[], training_check=check_item,
        actual_driver_exit=check['actual_driver_exit'], commitment=check['commitment'],
        models=check['models'], live_use_approved=True))


def check_record(check_item, check):
    c.require(check_item['path'] == prep(CHECK), 'The training self-check at PREP3/training/training_check.json')
    c.require(type(check) is dict and check.get('schema') == CHECK_SCHEMA
              and all(check.get(k) == v and type(check.get(k)) is type(v) for k, v in CHECK_FLAGS.items()),
              'Passed training self-check: two fixed models, no selection, no promotion, clean owned exits')
    c.require(check.get('independent_closeout_required') == prep(CLOSEOUT), 'The self-check names the training closeout')
    models = check.get('models')
    c.require(type(models) is list and [m.get('id') for m in models] == FIT_IDS
              and all(set(m) == {'id', 'weights_sha256', 'checkpoint'} for m in models)
              and len({m['weights_sha256'] for m in models}) == 2, 'Exactly cycle3_r0 then cycle3_r1, distinct weights')
    for key in ('actual_driver_exit', 'commitment', 'stage', 'driver_request'):
        c.require(type(check.get(key)) is dict and set(check[key]) == {'path', 'bytes', 'sha256'},
                  'Exact descriptor: ' + key)
    return check


def check_closeout(closeout_item, closeout, check_item, check):
    c.require(closeout_item['path'] == check['independent_closeout_required'], 'The closeout the self-check names')
    required = closeout_template(check_item, check)['required']
    c.require(type(closeout) is dict and all(closeout.get(k) == v for k, v in required.items())
              and closeout.get('approved') is True and closeout.get('live_use_approved') is True,
              'Independent passed training closeout of this exact self-check, driver exit and commitment')
    return closeout


def check_driver(check, validate_driver_exit):
    original, result = validate_driver_exit(check['actual_driver_exit'])
    payload = result['payload']
    c.require(original['operation'] == 'training' and original['stage'] == check['stage']
              and payload['status'] == 'passed' and payload['commitment'] == check['commitment']
              and payload['checkpoint_selection'] is False and payload['best_seed_selection'] is False
              and payload['automatic_promotion'] is False, 'Actual completed scientific training driver of this check')
    return original


def check_commitment(check, validate_commitment):
    commitment = validate_commitment(check['commitment'])
    rows = [dict(id=m['id'], weights_sha256=m['weights_sha256'], checkpoint=m['checkpoint']) for m in commitment['models']]
    c.require(rows == check['models'], 'Committed cycle3_r0/r1 equal the self-check models (no selection)')
    return rows


def _rules():
    from tools import future_training_rules_20261021 as guard
    return dict(ruleset_id=guard.RULESET_ID, catalogue_sha256=guard.CATALOGUE_SHA256, turn_contract=guard.TURN_CONTRACT)


def _validators():
    from tools.splendorust_cycle3_20261206 import launch
    from tools.splendorust_cycle3_training_20261206 import seal
    return launch.validate_driver_exit, seal.validate_commitment


def evaluate(check_item, closeout_item, *, read=read_bound, validate_driver_exit=None, validate_commitment=None):
    if validate_driver_exit is None or validate_commitment is None:
        validate_driver_exit, validate_commitment = _validators()
    c.require(check_item['path'] == prep(CHECK), 'The training self-check at PREP3/training/training_check.json')
    c.require(closeout_item['path'] == prep(CLOSEOUT), 'The closeout the self-check names')  # before any read
    check = check_record(check_item, read(check_item))
    closeout = check_closeout(closeout_item, read(closeout_item), check_item, check)
    driver = check_driver(check, validate_driver_exit)
    models = check_commitment(check, validate_commitment)
    return dict(schema=SCHEMA, status='admitted', training_check=check_item, training_closeout=closeout_item,
                actual_driver_exit=check['actual_driver_exit'], training_stage=check['stage'],
                training_driver_request=check['driver_request'], commitment=check['commitment'], models=models,
                driver_root=driver['root'], reference='cycle2_r0', candidates=list(FIT_IDS),
                designated_candidate='cycle3_r0', checkpoint_selection=False, automatic_promotion=False, rules=_rules(),
                closeout_reviewer_fields=sorted(closeout))


def admit(check_item, closeout_item, destination=DESTINATION):
    value = evaluate(check_item, closeout_item)
    return c.publish(c.PREP / destination, value)


def check(admission_item, *, read=read_bound, validate_driver_exit=None, validate_commitment=None):
    c.require(admission_item['path'] == prep(DESTINATION), 'The live admission record PREP3/live/admission01')
    value = read(admission_item)
    c.require(type(value) is dict and value.get('schema') == SCHEMA, 'Live training admission schema')
    again = evaluate(value['training_check'], value['training_closeout'], read=read,
                     validate_driver_exit=validate_driver_exit, validate_commitment=validate_commitment)
    c.require(value == again, 'Admission re-derives exactly from the accepted training records')
    return value
