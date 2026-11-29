"""Parallel execution within one fixed block; results always return schedule order."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from . import common as c,queue,audit

def pins(plan,lane=0):
    p=plan['placement']
    return dict(model_cpu=p['model_cpus'][lane],controller_cpus=p['controller_cpus'],original_allowed=p['original_allowed'])

def run_stage(folder,plan,owner,boundary,specs,*,stage,block,lanes,launch_job):
    folder=Path(folder);item=queue.prepare(folder/'queue',specs,stage=stage,block=block,lanes=lanes)
    requests=[dict(kind='lane',mode='lane',queue=item,lane=lane,**pins(plan,lane)) for lane in range(lanes)]
    executions=[];results=[];errors=[]
    def launch(lane):return launch_job(c.PACKAGE+'.worker',folder/f'lane_{lane}'/'worker',requests[lane])
    with ThreadPoolExecutor(max_workers=lanes) as pool:
        jobs={pool.submit(launch,lane):lane for lane in range(lanes)}
        for future in as_completed(jobs):
            lane=jobs[future]
            try:
                execution=future.result();executions.append(dict(lane=lane,request=requests[lane],execution=execution))
                result=audit.execution_payload(execution,requests[lane]);results.append(result)
            except BaseException as error:
                errors.append(repr(error));queue.fail(item,lane,repr(error))
    c.require(not errors,'Preserved lane failure; block incomplete: '+repr(errors))
    boundary();results.sort(key=lambda r:r['lane']);executions.sort(key=lambda r:r['lane'])
    for result in results:audit.verify_lane(result,plan,boundary)
    ordered=queue.verify(item,results)
    result=dict(status='passed',stage=stage,block=block,queue=item,executions=executions,lanes=results,ordered_games=ordered)
    result['receipt']=c.save(folder/'stage_receipt.json',result);return result

def run_replays(folder,plan,owner,boundary,game_items,*,launch_job):
    folder=Path(folder);request=dict(kind='replay',mode='replay',games=game_items,**pins(plan))
    execution=launch_job(c.PACKAGE+'.worker',folder/'serial'/'worker',request)
    result=audit.execution_payload(execution,request)
    proof=audit.verify_serial_replays(game_items,result['replayed'],plan,boundary)
    c.require(proof==c.read(c.resolve(result['replay_proof'])),'Exact independent serial replay acceptance')
    result=dict(status='passed',request=request,execution=execution,payload=result)
    result['receipt']=c.save(folder/'serial_stage_receipt.json',result);return result


def run_recovered_stage(folder,plan,owner,boundary,*,launch_job):
    """Complete paused block2 with144 preserved games and256 new endings."""
    from . import recovery_queue
    from ..recovery_evidence_gate import verify_original_evidence
    boundary();c.require(plan['phase']=='main' and 'recovery' in plan,'Separately authorized amended main recovery')
    old=verify_original_evidence(plan,boundary,full_services=False)
    folder=Path(folder);item=recovery_queue.prepare(folder/'queue')
    requests=[dict(kind='recovered_lane',mode='recovered_lane',queue=item,lane=lane,**pins(plan,lane)) for lane in range(4)]
    executions=[];results=[];errors=[]
    def launch(lane):return launch_job(c.PACKAGE+'.worker',folder/f'lane_{lane}'/'worker',requests[lane])
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(launch,lane):lane for lane in range(4)}
        for future in as_completed(jobs):
            lane=jobs[future]
            try:
                execution=future.result();executions.append(dict(lane=lane,request=requests[lane],execution=execution))
                results.append(audit.execution_payload(execution,requests[lane]))
            except BaseException as error:
                errors.append(repr(error));recovery_queue.fail(item,lane,repr(error))
    c.require(not errors,'Preserved recovered lane failure; block2 incomplete: '+repr(errors))
    boundary();results.sort(key=lambda r:r['lane']);executions.sort(key=lambda r:r['lane'])
    for result in results:audit.verify_lane(result,plan,boundary)
    new=recovery_queue.verify(item,results);ordered=old['preserved_block_games']+new
    result=dict(schema='recovered_live4096_stage_v2',status='passed',stage='main',block=2,queue=item,
        executions=executions,lanes=results,original_games=old['preserved_block_games'],new_games=new,
        ordered_games=ordered,original_attempt_remains_incomplete=True,predecessor_attempt_remains_incomplete=True)
    result['receipt']=c.save(folder/'stage_receipt.json',result)
    audit.verify_recovered_stage(result,plan,boundary)
    return result
