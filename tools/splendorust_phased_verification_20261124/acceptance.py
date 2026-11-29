"""Independent, saved-evidence-only acceptance of the separately frozen study.

This worker never plays or retries a decision. It checks the exact execution
receipts, every saved game, mandatory serial reproductions and schedule-ordered
statistical looks. Final owner/launcher exit remains a separate closeout check.
"""
from pathlib import Path
import gzip, hashlib, math, os, stat, sys
from tools.splendorust_live4096_resume3_20261123 import common as c, schedule, sequential as s, statistical_qualification as q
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


def verify_archive_manifest(item,root,freeze_sha,*,semantic_manifest=False,boundary=lambda:None):
    """Final exhaustive physical check; never satisfied by a semantic capsule.

    The caller supplies the pinned root/freeze from the immutable attempt chain.
    Hash every retained file, including unused tails, with exact path-set checks
    before and after. A partial imported artifact set cannot pass this function.
    """
    from tools.splendorust_future_pause_20261122.receipts import safe_path
    root=Path(root).absolute();receipt=read_bound(item,boundary)
    relative=root.relative_to(c.ROOT).as_posix()
    expected_status='passed_semantic_preservation_manifest' if semantic_manifest else 'passed'
    c.require(receipt['status']==expected_status and receipt['original_output']==relative and
        receipt['original_freeze_sha256']==freeze_sha,'Exact complete preservation root and frozen attempt')
    if semantic_manifest:
        c.require(receipt['raw_archive_rehashed'] is False and receipt['final_integrity_required'] is True,
            'Fast manifest honestly retains the full final byte check')
    inventory=receipt['inventory'];c.verify([inventory],boundary);rows={};casefolded=set()
    with gzip.open(c.resolve(inventory),'rb') as stream:
        for raw in stream:
            boundary();row=c.decode_bytes(raw)
            c.require(set(row) in ({'path','bytes','sha256'},{'path','bytes','sha256','mtime_ns'}),
                'Exact full-inventory artifact descriptor')
            path=row['path'];physical=safe_path(c.ROOT,path)
            c.require(physical.is_relative_to(root) and path not in rows and path.casefold() not in casefolded,
                'Exclusive nonaliased inventory path inside exact retained attempt')
            c.require(type(row['bytes']) is int and row['bytes']>=0 and isinstance(row['sha256'],str) and
                len(row['sha256'])==64 and all(x in '0123456789abcdef' for x in row['sha256']),
                'Original artifact length and digest')
            rows[path]={k:row[k] for k in ('path','bytes','sha256')};casefolded.add(path.casefold())
    c.require(rows and len(rows)==receipt['files'] and sum(x['bytes'] for x in rows.values())==receipt['physical_bytes'],
        'Complete nonempty retained file count and byte total')
    def physical_paths():
        found=set()
        for parent,dirs,files in os.walk(root,followlinks=False):
            for name in [*dirs,*files]:
                boundary();path=Path(parent)/name;info=path.lstat()
                c.require(not stat.S_ISLNK(info.st_mode) and not(getattr(info,'st_file_attributes',0)&0x400),
                    'No linked or reparse-point historical evidence')
            for name in files:found.add((Path(parent)/name).relative_to(c.ROOT).as_posix())
        return found
    c.require(physical_paths()==set(rows),'Exhaustive path inventory: no missing or extra retained file')
    observations={}
    for name,row in rows.items():
        boundary();path=safe_path(c.ROOT,name);before=path.stat();digest=hashlib.sha256()
        c.require(before.st_size==row['bytes'],'Original retained byte length')
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(c.MiB),b''):
                boundary();digest.update(chunk)
        after=path.stat()
        c.require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns) and digest.hexdigest()==row['sha256'],
            'Full retained raw bytes unchanged: '+name)
        observations[name]=(after.st_size,after.st_mtime_ns)
    c.require(physical_paths()==set(rows),'No retained file addition or deletion during final integrity')
    for name,observed in observations.items():
        boundary();info=safe_path(c.ROOT,name).stat()
        c.require((info.st_size,info.st_mtime_ns)==observed,'No earlier file changed during final integrity')
    return dict(status='passed',root=relative,original_freeze_sha256=freeze_sha,preservation=item,
        inventory=inventory,files=len(rows),physical_bytes=sum(x['bytes'] for x in rows.values()),
        exact_path_set=True,all_file_bytes_rehashed=True),rows


def verify_final_archive_integrity(plan,boundary=lambda:None):
    """Rehash all three stopped attempts, not merely imported proof subsets."""
    from tools.splendorust_live4096_resume3_20261123 import admission
    predecessor_item=plan['recovery']['original_plan'];predecessor=read_bound(predecessor_item,boundary)
    first_recovery_item=predecessor['recovery']['original_plan'];first_recovery=read_bound(first_recovery_item,boundary)
    original_item=first_recovery['recovery']['original_plan'];read_bound(original_item,boundary)
    roots=[(c.ORIGINAL_OUT,admission.FREEZE_SHA,predecessor_item,plan['recovery']['preservation'],True),
           (c.ROOT/'outputs/splendorust_live4096_resume_20261121_01',
            '3f92822b88dae527fd08ff10626a4b0d276509c1c0136819774d12fee2863d66',first_recovery_item,
            predecessor['recovery']['preservation'],False),
           (c.FIRST_OUT,'51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea',original_item,
            first_recovery['recovery']['preservation'],False)]
    proofs=[];all_rows={}
    for root,freeze_sha,freeze_item,manifest,semantic in roots:
        c.require(c.resolve(freeze_item)==root/'freeze.json' and freeze_item['sha256']==freeze_sha,
            'Only the three exact immutable predecessor attempts')
        proof,rows=verify_archive_manifest(manifest,root,freeze_sha,semantic_manifest=semantic,boundary=boundary)
        c.require(not set(rows).intersection(all_rows),'Disjoint complete retained attempt roots')
        proofs.append(proof);all_rows.update(rows)
    imported=read_bound(plan['recovery']['inherited_audit'],boundary)
    obligations=read_bound(imported['archive_obligations'],boundary)
    c.require(obligations['full_archive_integrity_required'] is True,'Imported archive obligation cannot be waived')
    seen=set()
    for item in obligations['artifacts']:
        boundary();c.require(item['path'] not in seen,'Unique retained checkpoint obligation');seen.add(item['path'])
        path=c.resolve(item)
        if any(path.is_relative_to(root) for root,_,_,_,_ in roots):
            c.require(all_rows.get(item['path'])==item,'Every imported raw obligation is in the complete rehashed archive')
        else:
            from tools.splendorust_live4096_final_audit_20261124.provenance import validate_external_obligation
            validate_external_obligation(item,plan,boundary)
    return dict(schema='live4096_third_final_raw_integrity_v1',status='passed',attempts=proofs,
        files=sum(x['files'] for x in proofs),physical_bytes=sum(x['physical_bytes'] for x in proofs),
        checkpoint_archive_obligations=imported['archive_obligations'],obligations_verified=len(seen),
        all_three_stopped_attempts_complete=True,all_file_bytes_rehashed=True,exact_path_sets=True,
        semantic_reuse_only=False,original_evidence_untouched=True,models_run=0,new_games_run=0)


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
    if 'recovery' in plan:
        from tools.splendorust_live4096_resume3_20261123 import continuity
        continuity.validate_contract(plan)
        continuity.validate_mapping(claim['clock_mapping'],claim,plan['limits'])
        c.require(owner.get('clock_mapping')==claim['clock_mapping'],'Actual worker release retains original reboot-clock mapping')
        if claim['clock_mapping']['qualification']:
            c.require(execution['monotonic_end']<=claim['clock_mapping']['qualification_monotonic_deadline'] and
                execution['unix_end']<=claim['clock_mapping']['qualification_utc_deadline'],
                'Every qualification execution ends within its bounded mapped deadline')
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


def audit_stage(item,plan,*,stage,block,boundary=lambda:None,services=None):
    if services is None:
        from .service import verify_services as services
    from . import audit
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
    recovered=stage=='main' and block==3 and 'recovery' in plan
    if recovered:
        c.require(saved.get('schema')=='recovered_live4096_stage_v3','Third amended block explicitly identifies recovered evidence')
        proof=audit.verify_recovered_stage(result,plan,boundary,services=services)
    else:
        c.require(saved.get('schema') not in ('recovered_live4096_stage_v1','recovered_live4096_stage_v2','recovered_live4096_stage_v3'),'Inherited blocks must use qualified prior receipts')
        proof=audit.verify_stage(result,plan,boundary,services=services)
    games=[]
    for row in proof['ordered_games']:
        ending=read_bound(row['game'],boundary)
        c.require(ending['spec']==row['spec'],'Scored ending is the independently audited scheduled game')
        games.append(dict(spec=ending['spec'],game=row['game'],candidate_points2=ending['candidate_points2'],
            plies=ending['plies'],reason=ending['reason']))
    return dict(stage=stage,block=block,games=games,proof=proof,receipt=item,
        executions=[row['execution'] for row in result['executions']],
        monotonic_start=min(x['monotonic_start'] for x in executed),
        monotonic_end=max(x['monotonic_end'] for x in executed),
        unix_start=min(x['unix_start'] for x in executed),unix_end=max(x['unix_end'] for x in executed))


def audit_replay(item,stage_result,plan,boundary=lambda:None,*,services=None):
    if services is None:
        from .service import verify_services as services
    from . import audit
    from tools.splendorust_live4096_resume3_20261123.live import transport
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
    service_proof=services(payload['services'],plan,boundary)
    c.require(service_proof==read_bound(payload['service_audit'],boundary),'All serial wire, native ownership and exit evidence')
    replay_sources=[move['source']['path'] for row in payload['replayed']
        for move in read_bound(row['replay'],boundary)['moves']]
    c.require(sorted(replay_sources)==audit.ordinary_sources(payload['services'],boundary=boundary),
        'Every serial response belongs to its own service; no extra or reused decision')
    c.require(stage_result['monotonic_end']<=checked['execution']['monotonic_start'],
        'Every new block worker exits before mandatory serial replay begins')
    if 'unix_end' in stage_result:c.require(stage_result['unix_end']<=checked['execution']['unix_start'],'UTC replay barrier')
    return dict(receipt=item,execution=result['execution'],proof=proof,
        monotonic_end=checked['execution']['monotonic_end'],unix_end=checked['execution']['unix_end'])


def audit_qualification(item,plan,boundary=lambda:None,*,services=None):
    if services is None:
        from .service import verify_services as services
    from . import audit
    from tools.splendorust_live4096_resume3_20261123.live import qualification,transport
    checked=verify_execution(item,plan,expected_module=c.PACKAGE+'.live.worker',boundary=boundary)
    c.require(checked['execution']['request']['kind']=='qualification','Actual-model correctness qualification role')
    payload=checked['payload'];saved=read_bound(payload['qualification'],boundary)
    c.require(saved['status']=='passed' and len(payload['services'])==1,'One identical-route three-network service')
    service_folder=c.resolve(payload['services'][0]).parent/'service'
    proof=qualification.verify_live_qualification(saved['requests'],plan,service_folder=service_folder,boundary=boundary)
    c.require(proof==saved['verification'] and proof['complete_decisions']==183 and
        proof['graph_fixtures']==33 and proof['qualification_requests']==30,
        'All three fixed networks, corrected counterexamples and saved exact numerical checks')
    service_proof=services(payload['services'],plan,boundary)
    c.require(service_proof==read_bound(payload['service_audit'],boundary),'Qualification service complete evidence and actual exit')
    c.require(sorted(row['source']['path'] for row in saved['requests'])==
        audit.ordinary_sources(payload['services'],qualification=True,boundary=boundary),
        'Every qualification request belongs to its own service with no extra call')
    return dict(execution=item,proof=proof,monotonic_end=checked['execution']['monotonic_end'],unix_end=checked['execution']['unix_end'])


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


def verify_study(summary,plan,*,boundary=lambda:None,services=None):
    if services is None:
        from .service import verify_services as services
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
    stages=[];replay_proofs=[];execution_items=[];all_sources=[];inherited=None
    if mode=='main' and 'recovery' in plan:
        from tools.splendorust_live4096_resume3_20261123.recovery_evidence_gate import verify_original_evidence
        inherited=verify_original_evidence(plan,boundary)
        c.require(len(items)>=4 and items[:3]==inherited['inherited_stages'] and replays[:3]==inherited['inherited_replays'] and
            summary['analyses'][:3]==inherited['inherited_looks'],'Preserve all three completed predecessor checkpoint barriers')
    for index,(item,replay) in enumerate(zip(items,replays,strict=True)):
        stage='operational' if mode=='qualification' else 'main';block=None if mode=='qualification' else index
        reused=inherited is not None and index<3
        if reused:
            current=inherited['inherited_stage_proofs'][index];reproduced=inherited['inherited_replay_proofs'][index]
            c.require(current['receipt']==item and reproduced['receipt']==replay,'Exact qualified inherited checkpoint proofs')
        else:
            current=audit_stage(item,plan,stage=stage,block=block,boundary=boundary,services=services)
            reproduced=audit_replay(replay,current,plan,boundary,services=services)
            execution_items.extend(current['executions']);execution_items.append(reproduced['execution'])
        if replay_proofs:
            c.require(replay_proofs[-1]['unix_end']<=current['unix_start'],'Previous serial replay barrier precedes next block in original UTC')
        stages.append(current);replay_proofs.append(reproduced)
        if 'decision_sources' in current['proof']:all_sources.extend(current['proof']['decision_sources'])
        else:
            for lane in current['proof']['lane_proofs']:all_sources.extend(lane['decision_sources'])
    c.require(len(all_sources)==len(set(all_sources)),'No accepted raw decision source reused across blocks')
    main_reports=[];qualification=None
    if mode=='qualification':
        qualification=audit_qualification(summary['qualification'],plan,boundary,services=services)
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
    final_integrity=None
    if inherited is not None:
        # This is the sole full retained-archive pass. Startup reuses compact
        # authenticated semantic checkpoints; final acceptance cannot do so.
        final_integrity=verify_final_archive_integrity(plan,boundary)
        c.require(final_integrity['status']=='passed' and final_integrity['all_three_stopped_attempts_complete'] is True and
            final_integrity['all_file_bytes_rehashed'] is True,'Final raw integrity is mandatory before main acceptance')
    return dict(schema=SCHEMA,status='passed',mode=mode,games=summary['games'],
        qualified_network_decisions=0 if qualification is None else qualification['proof']['complete_decisions'],
        played_decisions=sum(l['decisions'] for stage in stages for l in stage['proof']['lane_proofs'])+
            sum(len(stage['proof'].get('original_completed_timings',[])) for stage in stages),
        serial_replay_games=sum(x['proof']['games'] for x in replay_proofs),
        serial_replay_decisions=sum(x['proof']['exact_decisions'] for x in replay_proofs),
        timeout_forfeits=sum(l['failed_decisions'] for stage in stages for l in stage['proof']['lane_proofs']),
        stages=[x['receipt'] for x in stages],replays=[x['receipt'] for x in replay_proofs],
        executions=listed,fixture=fixture,statistical_stop=None if not main_reports else main_reports[-1]['decision'],
        outcome=None if not main_reports else main_reports[-1]['outcome'],
        move_timings_seconds=timing_summary([t for stage in stages for t in
            [*stage['proof'].get('original_completed_timings',[]),*[t for lane in stage['proof']['lane_proofs'] for t in lane['timings']]]]),
        parallel_play_seconds=sum(stage['monotonic_end']-stage['monotonic_start'] for stage in stages if inherited is None or stage['block']>=3),
        parallel_play_seconds_scope='New recovery worker intervals only; excludes the interrupted original run' if 'recovery' in plan else 'All original worker intervals',
        newly_completed_game_endings=summary['games']-1542 if 'recovery' in plan and mode=='main' else summary['games'],
        all_saved_games_independently_audited=True,mandatory_serial_replays_exact=True,
        qualified_prior_checkpoint_games_reused=1200 if inherited is not None else 0,
        qualified_prior_whole_game_replays_reused=12 if inherited is not None else 0,
        final_raw_archive_integrity=final_integrity,
        inherited_executions=[] if inherited is None else inherited['inherited_executions'],
        native_job_ownership_and_actual_worker_exits_verified=True,
        actual_exit_claim_scope='New recovery workers and services only; original interrupted services have startup ownership and present absence, not clean exits',
        schedule_ordered_barriers=True,no_new_models_or_games=True,
        amended_recovered_benchmark=bool('recovery' in plan and mode=='main'),
        benchmark_label='thrice_amended_recovered_benchmark' if inherited is not None else None,
        all_prior_attempts_remain_incomplete=inherited is not None,
        original_attempt_remains_incomplete=bool('recovery' in plan),
        original_interrupted_service_clean_exit_claimed=False,
        disclosed_interrupted_move_retries=12 if 'recovery' in plan and mode=='main' else 0,
        prior_disclosed_interrupted_move_retries=8 if inherited is not None else 0,
        newly_disclosed_interrupted_move_retries=4 if inherited is not None else 0,
        qualified_logging_exception=None if inherited is None else inherited['logging_exception'])


def validate_qualification_panel(games):
    c.require([x['spec']['game_index'] for x in games]==list(range(1200,1204)),
        'Predecessor block3 first two complete swapped pairs, fixed order')


def verify_recovery_qualification(summary,plan,*,boundary=lambda:None,services=None):
    if services is None:
        from .service import verify_services as services
    """Exact runtime admission plus four whole saved-game replays, never retries."""
    c.require(summary['schema']=='recovery_qualification_summary_v1' and
        summary['mode']=='recovery_qualification' and plan['phase']=='qualification',
        'Exact separately frozen recovery qualification summary')
    c.require(read_bound(summary['plan'],boundary)==plan,'Recovery qualification summary binds exact plan')
    c.require(summary['original_pending_moves_executed']==0 and summary['new_scientific_games']==0 and
        summary['replayed_completed_games']==4 and summary['reference']=='EF8A',
        'Recovery qualification never consumes authorized pending-move retries or changes the reference')
    c.verify(plan['worker_inputs'],boundary)
    fixture=audit_fixture(plan['detached_fixture'],boundary)
    qualified=audit_qualification(summary['qualification'],plan,boundary,services=services)
    originals=plan['recovery']['qualification_replays']
    c.require(len(originals)==4,'Exactly four frozen previously completed-game replays')
    games=[]
    for item in originals:
        ending=read_bound(item,boundary);c.require(ending['complete'] is True and ending['spec']['game_index'] in range(1200,1204),
            'Qualification never selects one of the interrupted moves or fresh scored games')
        games.append(dict(spec=ending['spec'],game=item))
    validate_qualification_panel(games)
    fake_stage=dict(stage='main',block=3,games=games,monotonic_end=qualified['monotonic_end'],unix_end=qualified['unix_end'])
    replayed=audit_replay(summary['replay'],fake_stage,plan,boundary,services=services)
    c.require(replayed['proof']['games']==4,'All four full saved trajectories exactly reproduced')
    expected=[summary['qualification'],replayed['execution']]
    c.require(len(summary['executions'])==2 and {c.digest(x) for x in summary['executions']}=={c.digest(x) for x in expected},
        'Every and only recovery qualification worker execution included')
    c.verify(plan['worker_inputs'],boundary)
    return dict(schema='live4096_recovery_qualification_acceptance_v1',status='passed',mode='recovery_qualification',
        qualified_network_decisions=qualified['proof']['complete_decisions'],serial_replay_games=4,
        serial_replay_decisions=replayed['proof']['exact_decisions'],executions=summary['executions'],fixture=fixture,
        qualification=summary['qualification'],replay=summary['replay'],new_scored_games=0,
        interrupted_decisions_retried=0,failed_decisions_retried=0,original_attempt_remains_incomplete=True,
        original_interrupted_service_clean_exit_claimed=False,
        native_job_ownership_and_actual_worker_exits_verified=True,
        owner_exit_verified=False,automatic_promotion=False)


def run(folder,plan,owner,boundary,request):
    from tools.future_training_rules_20261021 import verify_runtime_sources
    import psutil
    process=psutil.Process();process.cpu_affinity(plan['placement']['audit_cpus'])
    c.require(process.cpu_affinity()==plan['placement']['audit_cpus'],'Independent acceptance on assigned audit CPU')
    sources=verify_runtime_sources()
    c.require(sources==plan['corrected_source_receipt'],'Actual acceptance startup uses the frozen corrected sources')
    c.require(request.get('mode')=='acceptance' and set(request)=={'mode','summary'},'Only saved-evidence acceptance request')
    summary=read_bound(request['summary'],boundary)
    result=(verify_recovery_qualification(summary,plan,boundary=boundary)
            if summary.get('mode')=='recovery_qualification' else verify_study(summary,plan,boundary=boundary))
    c.require(process.cpu_affinity()==plan['placement']['audit_cpus'],'Acceptance audit affinity retained')
    c.require('torch' not in sys.modules,'Acceptance must not load a learned model or Torch runtime')
    return dict(result,summary=request['summary'],corrected_source_receipt=sources,audit_cpus=process.cpu_affinity(),
        model_calls=0,new_games=0,true_deadline_decisions_retried=0,
        disclosed_interrupted_move_retries=12 if summary.get('mode')=='main' and 'recovery' in plan else 0,
        original_reference='EF8A',
        automatic_promotion=False,owner_exit_verified=False,
        owner_exit_requirement='Separate launcher-observed actual owner exit and exact cleanup remain mandatory')
