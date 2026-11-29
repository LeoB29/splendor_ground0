"""Independent, saved-evidence-only acceptance of the separately frozen study.

This worker never plays or retries a decision. It checks the exact execution
receipts, every saved game, mandatory serial reproductions and schedule-ordered
statistical looks. Final owner/launcher exit remains a separate closeout check.
"""
from pathlib import Path
import math, sys
from . import common as c, schedule, sequential as s, statistical_qualification as q
from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations

SCHEMA='live4096_independent_acceptance_v1'


def timing_summary(values):
    c.require(bool(values) and all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=120 for x in values),
        'Finite completed original response clocks within the external allowance')
    ordered=sorted(values)
    def quantile(p):
        index=p*(len(ordered)-1);lower=math.floor(index);upper=math.ceil(index)
        return ordered[lower]+(ordered[upper]-ordered[lower])*(index-lower)
    edges=[0,1,2,3,4,5,10,30,60,120];counts=[0]*(len(edges)-1)
    for value in ordered:
        for i,(left,right) in enumerate(zip(edges,edges[1:])):
            if (left<=value<=right if i==0 else left<value<=right):counts[i]+=1;break
    c.require(sum(counts)==len(values),'Every completed response included once in timing histogram')
    return dict(count=len(values),mean=math.fsum(values)/len(values),median=quantile(.5),p95=quantile(.95),
        p99=quantile(.99),maximum=ordered[-1],over_one_second=sum(x>1 for x in values),
        histogram_edges_seconds=edges,histogram_counts=counts,
        population='All completed original playing decisions, both candidates and EF8A pooled; excludes replays and forfeits')


def read_bound(item,boundary=lambda:None):
    c.verify([item],boundary)
    return c.read(c.resolve(item))


def verify_execution(item,plan,*,expected_request=None,expected_module=None,boundary=lambda:None):
    """Successful Popen exit and kernel-proved identities, not a completion flag."""
    execution=read_bound(item,boundary)
    c.require(execution['status']=='passed' and type(execution['exit_code']) is int and
        execution['exit_code']==0 and execution['error'] is None and
        execution['cleanup_errors']==[] and execution['retries']==0,'Successful unretired actual owned execution')
    c.require(c.digest(read_bound(execution['plan'],boundary))==c.digest(plan),'Exact executed plan binding')
    if expected_request is not None:c.require(execution['request']==expected_request,'Exact intended execution request')
    if expected_module is not None:c.require(execution['module']==expected_module,'Exact intended worker module')
    c.require(execution['module'] in (c.PACKAGE+'.live.worker',c.PACKAGE+'.fixture',c.PACKAGE+'.acceptance'),
        'Only frozen owned worker roles')
    membership=verify_observations(execution)
    for identity in [execution['identity'],*execution['observed_owned_identities']]:
        boundary();c.require(not c.exact_alive(identity),'Every exact executed identity has exited')
    for prefix in ('monotonic','unix'):
        a,b=execution[prefix+'_start'],execution[prefix+'_end']
        c.require(type(a) in (float,int) and type(b) in (float,int) and math.isfinite(a) and math.isfinite(b)
            and 0<a<=b,'Finite ordered actual execution clocks')
    result=read_bound(execution['result'],boundary)
    c.require(result['status']=='passed' and result['error'] is None and
        result['identity']==execution['identity'] and result['module']==execution['module'] and
        result['request']==execution['request'],'Saved result belongs to the actual exited worker')
    owner_path=c.resolve(execution['result']).parent.parent/'owner.json'
    owner=c.read(owner_path)
    c.require(owner['identity']==execution['identity'] and owner['request']==execution['request'] and
        owner['module']==execution['module'] and owner['plan']==execution['plan'] and
        owner['windows_job_assigned'] is True and owner['model_work']==execution['model_work'],
        'Original atomic ownership release agrees with actual execution')
    claim=read_bound(owner['claim'],boundary)
    limit=plan['limits']['model_seconds' if execution['model_work'] else 'total_seconds']
    for clock in ('monotonic','unix'):
        origin=claim[clock+'_origin'];deadline=origin+limit
        c.require(owner[clock+'_origin']==origin and owner[clock+'_deadline']==deadline and
            origin<=execution[clock+'_start']<=execution[clock+'_end']<=deadline,
            'Original unextended owner clock contains the complete worker execution')
    return dict(execution=execution,payload=result['payload'],membership=membership)


def mandatory_replay_ids(stage,block=None):
    specs=schedule.stage_specs(stage,None if stage=='operational' else block)
    if stage=='operational':return [x['game_id'] for x in specs]
    first={}
    for spec in specs:first.setdefault(spec['candidate'],spec['pair_index'])
    return [x['game_id'] for x in specs if x['pair_index']==first[x['candidate']]]


def pair_records(games,descriptors):
    """Pair order and candidate-seat labels come from the frozen schedule."""
    indexed={}
    for game in games:
        spec=game['spec'];schedule.validate_spec(spec)
        c.require(spec['game_id'] not in indexed,'Every scored game appears once')
        indexed[spec['game_id']]=game
    out=[]
    for row in descriptors:
        if not any(key in indexed for key in row['game_ids']):continue
        c.require(all(key in indexed for key in row['game_ids']),'No half pair enters a statistical look')
        values=[indexed[key] for key in row['game_ids']]
        c.require([x['spec']['candidate_seat'] for x in values]==[0,1],
            'Frozen pair descriptors and score vectors use candidate-seat order')
        for value in values:
            spec=value['spec'];points=value['candidate_points2']
            c.require(spec['stage']=='main' and spec['pair_index']==row['pair_index'] and
                spec['pair_id']==row['pair_id'] and spec['candidate']==row['candidate'] and
                type(points) is int and points in (0,1,2),'Exact candidate/pair score from independently audited game')
        out.append(dict(row,game_scores=[x['candidate_points2']/2 for x in values]))
    c.require(len(out)*2==len(games),'No unassigned game or operational game is scored')
    return out


def verify_analysis_chain(analyses,game_blocks,descriptors,calibration,*,stages=None,replays=None,boundary=lambda:None):
    c.require(type(analyses) is list and len(analyses)==len(game_blocks) and 1<=len(analyses)<=9,
        'One barrier look for every complete main block')
    s.validate_schedule(descriptors);accumulated=[];reports=[]
    for block,(item,games) in enumerate(zip(analyses,game_blocks,strict=True)):
        boundary();c.require(len(games)==400,'Exactly400 complete games per main barrier')
        accumulated.extend(games);saved=read_bound(item,boundary);report=saved['analysis']
        records=pair_records(accumulated,descriptors)
        c.require(saved['status']=='passed' and saved['look_pairs']==(block+1)*200 and saved['completed']==records,
            'Exact independently reconstructed schedule-prefix look evidence')
        proof=s.verify_ordered(descriptors,records,calibration,(block+1)*200,report)
        c.require(saved['independent_arithmetic_check']==proof,'Independent arithmetic receipt matches full recomputation')
        if stages is not None:c.require(saved['preceding_stage']==stages[block],'Look binds its preceding completed block')
        if replays is not None:c.require(saved['preceding_serial_replays']==replays[block],'Look binds its preceding exact serial replays')
        c.require(report['outside_decision_set_pair_ids']==[],'Barrier prevents any out-of-look scored game')
        if block<len(analyses)-1:c.require(report['decision']['stop'] is False,'No new block after a stopping decision')
        reports.append(report)
    c.require(reports[-1]['decision']['stop'] is True,'A completed main study must reach its frozen stopping rule')
    return reports


def audit_stage(item,plan,*,stage,block,boundary=lambda:None):
    from .live import audit
    saved=read_bound(item,boundary);result=dict(saved,receipt=item)
    c.require(saved['status']=='passed' and saved['stage']==stage and saved['block']==block,
        'Exact stage and block assignment')
    c.require([row['spec'] for row in result['ordered_games']]==schedule.stage_specs(stage,None if stage=='operational' else block),
        'Every scheduled game present in its frozen order before a barrier')
    c.require([row['lane'] for row in result['executions']]==list(range(4)),
        'Exactly four assigned lanes, including empty completed lanes')
    executed=[]
    for row in result['executions']:
        executed.append(verify_execution(row['execution'],plan,expected_request=row['request'],
            expected_module=c.PACKAGE+'.live.worker',boundary=boundary)['execution'])
    proof=audit.verify_stage(result,plan,boundary)
    games=[]
    for row in proof['ordered_games']:
        ending=read_bound(row['game'],boundary)
        c.require(ending['spec']==row['spec'],'Scored ending is the independently audited scheduled game')
        games.append(dict(spec=ending['spec'],game=row['game'],candidate_points2=ending['candidate_points2'],
            plies=ending['plies'],reason=ending['reason']))
    return dict(stage=stage,block=block,games=games,proof=proof,receipt=item,
        executions=[row['execution'] for row in result['executions']],
        monotonic_start=min(x['monotonic_start'] for x in executed),
        monotonic_end=max(x['monotonic_end'] for x in executed))


def audit_replay(item,stage_result,plan,boundary=lambda:None):
    from .live import audit, transport
    result=read_bound(item,boundary)
    c.require(result['status']=='passed','Complete mandatory serial replay stage')
    ids=mandatory_replay_ids(stage_result['stage'],stage_result['block'])
    indexed={row['spec']['game_id']:row['game'] for row in stage_result['games']}
    originals=[indexed[key] for key in ids]
    request=result['request']
    c.require(request['kind']==request['mode']=='replay' and request['games']==originals and
        request['model_cpu']==plan['placement']['model_cpus'][0],
        'Mandatory serial replay selects first pair per candidate, on one fixed lane')
    checked=verify_execution(result['execution'],plan,expected_request=request,
        expected_module=c.PACKAGE+'.live.worker',boundary=boundary)
    payload=checked['payload']
    c.require(payload==result['payload'] and payload['status']=='passed' and payload['kind']=='replay' and
        payload['games']==originals,'Replay result binds exact executed serial work')
    c.require(read_bound(payload['receipt'],boundary)=={k:v for k,v in payload.items() if k!='receipt'},
        'Complete serial worker receipt')
    proof=audit.verify_serial_replays(originals,payload['replayed'],plan,boundary)
    c.require(proof==read_bound(payload['replay_proof'],boundary),'Independent exact whole-trajectory replay proof')
    services=transport.verify_services(payload['services'],plan,boundary)
    c.require(services==read_bound(payload['service_audit'],boundary),'All serial wire, native ownership and exit evidence')
    replay_sources=[move['source']['path'] for row in payload['replayed']
        for move in read_bound(row['replay'],boundary)['moves']]
    c.require(sorted(replay_sources)==audit.ordinary_sources(payload['services'],boundary=boundary),
        'Every serial response belongs to its own service; no extra or reused decision')
    c.require(stage_result['monotonic_end']<=checked['execution']['monotonic_start'],
        'Every block worker exits before mandatory serial replay begins')
    return dict(receipt=item,execution=result['execution'],proof=proof,
        monotonic_end=checked['execution']['monotonic_end'])


def audit_qualification(item,plan,boundary=lambda:None):
    from .live import qualification,transport,audit
    checked=verify_execution(item,plan,expected_module=c.PACKAGE+'.live.worker',boundary=boundary)
    c.require(checked['execution']['request']['kind']=='qualification','Actual-model correctness qualification role')
    payload=checked['payload'];saved=read_bound(payload['qualification'],boundary)
    c.require(saved['status']=='passed' and len(payload['services'])==1,'One identical-route three-network service')
    service_folder=c.resolve(payload['services'][0]).parent/'service'
    proof=qualification.verify_live_qualification(saved['requests'],plan,service_folder=service_folder,boundary=boundary)
    c.require(proof==saved['verification'] and proof['complete_decisions']==183 and
        proof['graph_fixtures']==33 and proof['qualification_requests']==30,
        'All three fixed networks, corrected counterexamples and saved exact numerical checks')
    services=transport.verify_services(payload['services'],plan,boundary)
    c.require(services==read_bound(payload['service_audit'],boundary),'Qualification service complete evidence and actual exit')
    c.require(sorted(row['source']['path'] for row in saved['requests'])==
        audit.ordinary_sources(payload['services'],qualification=True,boundary=boundary),
        'Every qualification request belongs to its own service with no extra call')
    return dict(execution=item,proof=proof,monotonic_end=checked['execution']['monotonic_end'])


def audit_fixture(item,boundary=lambda:None):
    result=read_bound(item,boundary)
    c.require(result['status']=='passed' and result['detached'] is True and
        result['models']==result['games']==0 and len(result['cases'])==2,
        'Both actual detached model-free ownership fixtures')
    c.verify(result['inputs'],boundary)
    for index,case in enumerate(result['cases']):
        fail=bool(index);c.require(case['failure_preserved'] is fail and case['exit_code']==0 and
            not c.exact_alive(case['identity']),'Observed detached owner exit, including intended failure')
        owner=read_bound(case['result'],boundary)
        c.require(owner['status']=='passed' and owner['identity']==case['identity'] and
            owner['expected_failure_preserved'] is fail and owner['models']==owner['games']==0,
            'Actual detached fixture owner completion')
        execution=read_bound(case['execution'],boundary)
        verify_observations(execution)
        for identity in [execution['identity'],*execution['observed_owned_identities']]:
            c.require(not c.exact_alive(identity),'Every fixture worker identity absent')
        c.require(execution['cleanup_errors']==[] and execution['retries']==0 and
            execution['exit_code']==int(fail) and execution['status']==('failed' if fail else 'passed'),
            'Intended negative fixture preserved with exact exit code and no retry')
        worker=read_bound(execution['result'],boundary)
        c.require(worker['identity']==execution['identity'] and worker['module']==c.PACKAGE+'.fixture' and
            worker['request']==dict(mode='fixture',fail=fail),'Exact intended model-free fixture')
        if fail:c.require('Intentional preserved detached fixture failure' in worker['error'],'Only intended negative fixture')
        else:
            fixture_plan=read_bound(execution['plan'],boundary)
            verify_execution(case['execution'],fixture_plan,expected_request=dict(mode='fixture',fail=False),
                expected_module=c.PACKAGE+'.fixture',boundary=boundary)
    return dict(status='passed',actual_detached_cases=2,intended_failure_preserved=True)


def verify_study(summary,plan,*,boundary=lambda:None):
    c.require(summary['mode'] in ('qualification','main') and
        summary['schema']=='live4096_'+summary['mode']+'_summary_v1','Exact qualification or main summary')
    c.require(read_bound(summary['plan'],boundary)==plan,'Summary belongs to exact frozen plan')
    c.require(plan['outcome_rule']==s.OUTCOME_RULE and plan['designated_candidate']==s.DESIGNATED_CANDIDATE,
        'User-approved superiority rule and pre-designated model')
    c.require(summary['calibration'] in list(c.nested_artifacts(plan)),'Exact calibration bound in this freeze')
    calibration=read_bound(summary['calibration'],boundary);q.verify_qualification(calibration)
    c.verify(plan['worker_inputs'],boundary)
    fixture=audit_fixture(plan['detached_fixture'],boundary)
    mode=summary['mode'];items=summary['stages'];replays=summary['replays']
    c.require(type(items) is list and len(items)==len(replays) and
        ((mode=='qualification' and len(items)==1) or (mode=='main' and 1<=len(items)<=9)),
        'One mandatory replay barrier per scheduled completed stage')
    stages=[];replay_proofs=[];execution_items=[];all_sources=[]
    for index,(item,replay) in enumerate(zip(items,replays,strict=True)):
        stage='operational' if mode=='qualification' else 'main';block=None if mode=='qualification' else index
        current=audit_stage(item,plan,stage=stage,block=block,boundary=boundary)
        if replay_proofs:c.require(replay_proofs[-1]['monotonic_end']<=current['monotonic_start'],
            'Previous complete serial replay barrier precedes every next-block worker')
        stages.append(current);reproduced=audit_replay(replay,current,plan,boundary)
        replay_proofs.append(reproduced);execution_items.extend(current['executions']);execution_items.append(reproduced['execution'])
        for lane in current['proof']['lane_proofs']:all_sources.extend(lane['decision_sources'])
    c.require(len(all_sources)==len(set(all_sources)),'No accepted raw decision source reused across blocks')
    main_reports=[];qualification=None
    if mode=='qualification':
        qualification=audit_qualification(summary['qualification'],plan,boundary)
        execution_items.append(summary['qualification'])
        c.require(qualification['monotonic_end']<=stages[0]['monotonic_start'],
            'Actual numerical and corrected-rules qualification completed before operational games began')
        c.require(summary.get('analyses',[])==[] and summary['games']==8 and
            summary['all_operational_passed'] is True and summary['model_calls_exact'] is True,
            'Eight excluded operational games, all exact, no scored look')
        c.require(sum(l['failed_decisions'] for stage in stages for l in stage['proof']['lane_proofs'])==0,
            'Operational qualification has no timeout loss')
        from tools.splendorust_collection4096_20261115.owner import output_bytes
        physical=output_bytes(c.resolve(items[0]).parent)+output_bytes(c.resolve(replays[0]).parent)
        bytes_per_game=summary['bytes_per_game'];needed=summary['required_main_free_bytes']
        c.require(type(bytes_per_game) in (int,float) and math.isfinite(bytes_per_game) and bytes_per_game>0 and
            summary['measured_operational_and_full_replay_bytes']==physical and bytes_per_game==physical/8 and
            summary['main_evidence_cap']==math.ceil(1.25*bytes_per_game*3600) and
            needed==math.ceil(1.25*bytes_per_game*3600+5*c.GiB),'Independently measured final launch disk allowance')
    else:
        c.require(summary['games']==400*len(stages),'Every completed main game remains in the analysis')
        pairs=read_bound(plan['pair_schedule'],boundary)['main']
        main_reports=verify_analysis_chain(summary['analyses'],[x['games'] for x in stages],pairs,calibration,
            stages=items,replays=replays,boundary=boundary)
    listed=summary['executions']
    c.require(len(listed)==len({c.digest(x) for x in listed}) and
        {c.digest(x) for x in listed}=={c.digest(x) for x in execution_items},
        'Complete actual worker execution inventory; no omitted or extra worker')
    c.verify(plan['worker_inputs'],boundary)
    return dict(schema=SCHEMA,status='passed',mode=mode,games=summary['games'],
        qualified_network_decisions=0 if qualification is None else qualification['proof']['complete_decisions'],
        played_decisions=sum(l['decisions'] for stage in stages for l in stage['proof']['lane_proofs']),
        serial_replay_games=sum(x['proof']['games'] for x in replay_proofs),
        serial_replay_decisions=sum(x['proof']['exact_decisions'] for x in replay_proofs),
        timeout_forfeits=sum(l['failed_decisions'] for stage in stages for l in stage['proof']['lane_proofs']),
        stages=[x['receipt'] for x in stages],replays=[x['receipt'] for x in replay_proofs],
        executions=listed,fixture=fixture,statistical_stop=None if not main_reports else main_reports[-1]['decision'],
        outcome=None if not main_reports else main_reports[-1]['outcome'],
        move_timings_seconds=timing_summary([t for stage in stages for lane in stage['proof']['lane_proofs'] for t in lane['timings']]),
        parallel_play_seconds=sum(stage['monotonic_end']-stage['monotonic_start'] for stage in stages),
        all_saved_games_independently_audited=True,mandatory_serial_replays_exact=True,
        native_job_ownership_and_actual_worker_exits_verified=True,
        schedule_ordered_barriers=True,no_new_models_or_games=True)


def run(folder,plan,owner,boundary,request):
    from tools.future_training_rules_20261021 import verify_runtime_sources
    import psutil
    process=psutil.Process();process.cpu_affinity(plan['placement']['audit_cpus'])
    c.require(process.cpu_affinity()==plan['placement']['audit_cpus'],'Independent acceptance on assigned audit CPU')
    sources=verify_runtime_sources()
    c.require(sources==plan['corrected_source_receipt'],'Actual acceptance startup uses the frozen corrected sources')
    c.require(request.get('mode')=='acceptance' and set(request)=={'mode','summary'},'Only saved-evidence acceptance request')
    summary=read_bound(request['summary'],boundary)
    result=verify_study(summary,plan,boundary=boundary)
    c.require(process.cpu_affinity()==plan['placement']['audit_cpus'],'Acceptance audit affinity retained')
    c.require('torch' not in sys.modules,'Acceptance must not load a learned model or Torch runtime')
    return dict(result,summary=request['summary'],corrected_source_receipt=sources,audit_cpus=process.cpu_affinity(),
        model_calls=0,new_games=0,failed_decisions_retried=0,original_reference='EF8A',
        automatic_promotion=False,owner_exit_verified=False,
        owner_exit_requirement='Separate launcher-observed actual owner exit and exact cleanup remain mandatory')
