"""Same accepted Main-root decoder and batch conversion, new explicit lineage."""
from collections import Counter
from copy import deepcopy
from . import common as c
from tools import future_training_rules_20261021 as guard
from tools.external_strength_screen_20261018 import rules
from tools.splendorust_selfplay_pilot_resume2_20261103 import data as accepted

IDENTITY=dict(accepted.IDENTITY)
decode_row=accepted.decode_row
collate_arrays=accepted.collate_arrays
signed_outcomes=accepted.signed_outcomes
GAME_SCHEMA='cycle2_corrected_target_game_v1'
CORPUS_SCHEMA='cycle2_corrected_target_corpus_v1'

def initial_snapshot(spec):
    c.require(type(spec['seed_decimal']) is str and spec['seed_decimal'].isdigit() and
        type(spec['start_player']) is int and spec['start_player'] in (0,1), 'Frozen initial seed and seat')
    state=rules.CorrectedEnv(seed=int(spec['seed_decimal'])).initial_state()
    state.current_player=state.start_player=spec['start_player']
    result=rules.serialize_snapshot(state);guard.decode_training_snapshot(result);return result

def validate_row(row,spec,before,ply):
    from .audit import verify_move
    c.require(row['spec']==spec and row['game_id']==spec['game_id'] and row['before']==before and row['ply']==ply,
        'Exact contiguous scheduled move')
    verify_move(row)
    decoded=decode_row(row,expected_spec=spec,expected_ply=ply,expected_quota=512)
    c.require(row['actor']==decoded['actor'], 'Absolute actor binding')
    if decoded['eligible']:
        decoded['root_q_win_credit']=row['training_capture']['native_capture']['root_value']
    return decoded

def load_game(document,spec,*,boundary=lambda:None):
    """Descriptor or already-authenticated document -> metadata plus examples."""
    if set(document)=={'path','bytes','sha256'}: document=c.read_artifact(document,boundary)
    accepted.verify_identity(document)
    c.require(document['schema']==GAME_SCHEMA and document['spec']==spec and document['reason']=='completed',
        'Only exact naturally completed scheduled games')
    c.require(document['teacher']['model_id']==c.TEACHER and document['teacher']['weights_sha256']==c.WEIGHTS, 'Explicit r0 provenance')
    before=initial_snapshot(spec)
    c.require(document['initial']==before and 0<len(document['rows'])<=2000, 'Original initial and bounded trajectory')
    examples=[];exclusions=Counter();previous_pass=False
    for ply,item in enumerate(document['rows']):
        boundary();row=c.read_artifact(item,boundary)
        c.require(row['teacher']==document['teacher'], 'Same frozen teacher in every move')
        decoded=validate_row(row,spec,before,ply)
        is_pass=row['action']['action_type']=='PASS'
        c.require(not(previous_pass and is_pass) and before!=row['after'], 'No deadlock or invented outcome')
        previous_pass=is_pass;before=row['after']
        if decoded['eligible']:
            decoded['source_move']=deepcopy(item);examples.append(decoded)
        else:exclusions[decoded['reason']]+=1
    c.require(before==document['final'], 'Exact full terminal trajectory')
    winner=guard.require_official_terminal_target(before,'completed')
    c.require(document['winner']==winner and (winner is None or type(document['winner']) is int) and examples,
        'Official winner with genuine Main roots')
    for example in examples:
        example.update(value=signed_outcomes(before,'completed',example['actor']),game_id=spec['game_id'],game_index=spec['game_index'])
    for start in range(0,len(examples),32):
        selected=examples[start:start+32];arrays=collate_arrays(selected,[1.]*len(selected))
        c.require(arrays['tokens'].reshape(len(selected),-1).tolist()==[x['tokens'] for x in selected], 'Actual unchanged fitting batch conversion')
    return dict(spec=spec,plies=len(document['rows']),eligible_roots=len(examples),exclusions=dict(exclusions),
        winner=winner,examples=examples,game_sha256=c.digest(document))

def build_manifest(games,*,role,teacher,plan,schedule):
    c.require(role in ('train','assessment'), 'Declared separately sealed role')
    core=dict(schema=CORPUS_SCHEMA,role=role,games=deepcopy(games),teacher=deepcopy(teacher),plan=deepcopy(plan),schedule=deepcopy(schedule))
    return dict(core,metadata=dict(schema='corrected_training_data_v1',**IDENTITY,data_sha256=c.digest(core)))

def validate_manifest(manifest,expected_specs):
    c.require(set(manifest)=={'schema','role','games','teacher','plan','schedule','metadata'} and manifest['schema']==CORPUS_SCHEMA, 'Exact manifest contract')
    guard.require_data_contract(manifest['metadata'])
    c.require(manifest==build_manifest(manifest['games'],role=manifest['role'],teacher=manifest['teacher'],plan=manifest['plan'],schedule=manifest['schedule']), 'Authenticated corrected corpus inventory')
    c.require(manifest['teacher']['model_id']==c.TEACHER and manifest['teacher']['weights_sha256']==c.WEIGHTS, 'Exact adopted source teacher')
    c.require([x['spec'] for x in manifest['games']]==expected_specs and expected_specs and
        all(set(x)=={'spec','document'} for x in manifest['games']), 'Every exact scheduled game once')
    c.require(len({x['document']['path'] for x in manifest['games']})==len(expected_specs) and
        len({x['game_id'] for x in expected_specs})==len(expected_specs) and
        len({x['seed_decimal'] for x in expected_specs})==len(expected_specs), 'Disjoint game/file/seed inventory')
    expected={'train'} if manifest['role']=='train' else {'validation','offline'}
    c.require(set(x['split'] for x in expected_specs)<=expected, 'Sealed assessment never training data')

def load_corpus(manifest,*,expected_specs,boundary=lambda:None,sink=None):
    validate_manifest(manifest,expected_specs);games=[];count=0
    for entry in manifest['games']:
        loaded=load_game(entry['document'],entry['spec'],boundary=boundary)
        examples=loaded.pop('examples');count+=len(examples)
        if sink is not None:sink(entry['spec'],examples)
        games.append(loaded)
    return dict(status='actual_cycle2_loader_passed',games=games,game_count=len(games),eligible_roots=count,
        training_updates=0,actual_training_loader_used=True,historical_training_loader_used=False,**IDENTITY)
