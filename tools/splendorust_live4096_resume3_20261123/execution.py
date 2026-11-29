"""Excluded qualification, then separately authorized schedule-order live study."""
import math,time
from . import common as c,schedule,sequential
from .live import scheduler,audit
from tools.splendorust_collection4096_20261115.owner import output_bytes

def completed_pairs(ordered_games,pairs):
 mapping={}
 for row in ordered_games:
  spec=row['spec'];schedule.validate_spec(spec);gid=spec['game_id']
  c.require(gid not in mapping,'No duplicate completed game')
  c.verify([row['game']]);game=c.read(c.resolve(row['game']))
  c.require(game['spec']==spec,'Exact completed prospective specification')
  winner=game['winner'];c.require(winner is None or type(winner) is int and winner in (0,1),'Official winner or draw')
  score=.5 if winner is None else float(winner==spec['candidate_seat'])
  mapping[gid]=(spec,score)
 result=[]
 for pair in pairs:
  ids=pair['game_ids']
  if not any(g in mapping for g in ids):continue
  c.require(all(g in mapping for g in ids),'Complete swapped pair before look')
  c.require([mapping[g][0]['candidate_seat'] for g in ids]==[0,1],'Candidate-seat ordered game scores')
  c.require(all(mapping[g][0]['candidate']==pair['candidate'] for g in ids),'Fixed candidate per setup')
  result.append(dict(pair,game_scores=[mapping[g][1] for g in ids]))
 c.require(len(result)*2==len(mapping),'Every completed game scored exactly once')
 return result

def mandatory_games(ordered,block):
 # Prospectively first pair of each fixed seed in each400-game block.
 selected=[r['game'] for r in ordered if r['spec']['pair_index'] in (block*200,block*200+1)]
 c.require(len(selected)==4,'Exactly two entire swapped pairs for serial replay')
 return selected

def execute(plan,jobs,root,*,qualification):
 boundary=lambda:jobs.guard(False);owner=c.read(jobs.claim_path)
 stages=[];replays=[];analyses=[];ordered=[];network=None
 calibration=plan['statistical_qualification'];cal=c.read(c.resolve(calibration))
 if qualification:
  c.status(root/'stage.json',dict(stage='recovery_network_and_corrected_rules_qualification',time=c.now()))
  network=jobs.launch_job(c.PACKAGE+'.live.worker',root/'network/worker',
   dict(mode='qualification',kind='qualification',**scheduler.pins(plan)))
  c.status(root/'stage.json',dict(stage='four_completed_games_exact_replay',time=c.now()))
  replay=scheduler.run_replays(root/'replays',plan,owner,boundary,
   plan['recovery']['qualification_replays'],launch_job=jobs.launch_job)
  summary=dict(schema='recovery_qualification_summary_v1',status='passed',mode='recovery_qualification',
   plan=c.artifact(jobs.plan_path),qualification=network,replay=replay['receipt'],
   executions=list(jobs.receipts),original_pending_moves_executed=0,new_scientific_games=0,
   replayed_completed_games=4,reference='EF8A',no_promotion=True)
  summary_item=c.save(root/'qualification_summary.json',summary)
  c.status(root/'stage.json',dict(stage='independent_recovery_qualification_acceptance',time=c.now()))
  acceptance=jobs.launch_job(c.PACKAGE+'.acceptance',root/'acceptance/worker',
   dict(mode='acceptance',summary=summary_item),model=False)
  c.status(root/'stage.json',dict(stage='qualification_verified_awaiting_actual_exit',time=c.now()))
  return dict(status='verified_pending_actual_root_exit',summary=summary_item,
   independent_acceptance=acceptance,no_automatic_promotion=True,no_automatic_followup=True)
 else:
  quantities={};pairs=schedule.pair_descriptors('main');sequential.validate_schedule(pairs)
  from .recovery_evidence_gate import verify_original_evidence
  inherited=verify_original_evidence(plan)
  stages=list(inherited['inherited_stages']);replays=list(inherited['inherited_replays']);analyses=list(inherited['inherited_looks'])
  ordered=[row for row in inherited['original_games'] if row['spec']['game_index']<1200]
  c.require(len(stages)==len(replays)==len(analyses)==3 and len(ordered)==1200,'Exactly three verified unchanged checkpoint blocks inherited')
  for block in range(3,9):
   boundary();c.status(root/'stage.json',dict(stage='main_games',block=block,time=c.now()))
   if block==3:
    stage=scheduler.run_recovered_stage(root/'blocks'/'b03',plan,owner,boundary,launch_job=jobs.launch_job)
   else:
    stage=scheduler.run_stage(root/'blocks'/f'b{block:02d}',plan,owner,boundary,schedule.stage_specs('main',block),
     stage='main',block=block,lanes=4,launch_job=jobs.launch_job)
   stages.append(stage['receipt']);ordered.extend(stage['ordered_games'])
   c.status(root/'stage.json',dict(stage='mandatory_serial_replays',block=block,time=c.now()))
   replay=scheduler.run_replays(root/'replays'/f'b{block:02d}',plan,owner,boundary,
    mandatory_games(stage['ordered_games'],block),launch_job=jobs.launch_job)
   replays.append(replay['receipt'])
   completed=completed_pairs(ordered,pairs);look=(block+1)*200
   analysis=sequential.analyze_ordered(pairs,completed,cal,look)
   proof=sequential.verify_ordered(pairs,completed,cal,look,analysis)
   item=c.save(root/'looks'/f'look{look:04d}.json',dict(status='passed',look_pairs=look,
    completed=completed,analysis=analysis,independent_arithmetic_check=proof,
    preceding_stage=stage['receipt'],preceding_serial_replays=replay['receipt']))
   analyses.append(item)
   c.status(root/'stage.json',dict(stage='scheduled_look_complete',block=block,look_pairs=look,
    stop=analysis['decision']['stop'],time=c.now()))
   if analysis['decision']['stop']:break
  c.require(analysis['decision']['stop'],'A complete main result requires a frozen stopping look')
 summary=dict(schema='live4096_qualification_summary_v1' if qualification else 'live4096_main_summary_v1',
  status='passed',mode='qualification' if qualification else 'main',plan=c.artifact(jobs.plan_path),
  qualification=network,stages=stages,replays=replays,calibration=calibration,analyses=analyses,
  executions=list(jobs.receipts),games=len(ordered),no_promotion=True,reference='EF8A',
  benchmark_label='thrice_amended_recovered_benchmark',original_attempt_status='incomplete_preserved',
  recovery=plan['recovery'],**quantities)
 summary_item=c.save(root/('qualification_summary.json' if qualification else 'main_summary.json'),summary)
 c.status(root/'stage.json',dict(stage='independent_saved_evidence_acceptance',time=c.now()))
 acceptance=jobs.launch_job(c.PACKAGE+'.acceptance',root/'acceptance/worker',
  dict(mode='acceptance',summary=summary_item),model=False)
 c.status(root/'stage.json',dict(stage='verified_awaiting_actual_owner_exit',time=c.now()))
 return dict(status='verified_pending_actual_root_exit',summary=summary_item,
  independent_acceptance=acceptance,no_automatic_promotion=True,no_automatic_followup=True)
