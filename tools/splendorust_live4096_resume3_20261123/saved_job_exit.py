"""Actual saved-only audit exits bound to their exact commands and output capsules."""
from . import common as c

def bound(item,boundary):
    c.verify([item],boundary);return c.read(c.resolve(item))

def verify_job(recovery,name,module,output_item,boundary):
    result=bound(recovery[name+'_execution'],boundary)
    process=bound(recovery[name+'_process'],boundary)
    request=bound(recovery[name+'_request'],boundary)
    c.require(result['status']=='passed' and type(result['exit_code']) is int and result['exit_code']==0 and
        result['actual_exit_confirmed'] is True and result['models']==result['games']==0 and
        request['models']==request['games']==0 and result['identity']==process['identity'] and
        not c.exact_alive(result['identity']),'Actual saved-only worker exit0 and exact absence')
    command=process['command']
    c.require(command==request['command'] and command[1:5]==['-B','-u','-m',c.PACKAGE+'.'+module] and
        command[5]=='--output' and c.normalized(command[6])==c.resolve(output_item).parent and
        request['original_total_utc_deadline']==1795909601.973923,'Exact frozen saved-only entry point and output')
    output=bound(output_item,boundary)
    if name=='checkpoint':
        c.require(result['source_unchanged'] is True and result['source']==request['source']==output['source'],
            'Checkpoint import source matches passed capsule')
        c.verify([result['source']],boundary)
    else:
        c.require(result['sources_unchanged'] is True and result['sources']==request['sources'] and
            c.artifact(c.ROOT/c.PACKAGE.replace('.','/')/(module+'.py')) in result['sources'],
            'Preservation manifest source unchanged')
        c.verify(result['sources'],boundary)
        c.require(command[7:9]==['--checkpoint',str(c.resolve(recovery['checkpoint_reuse']))] and
            command[9:11]==['--tail',str(c.resolve(recovery['tail_audit']))],
            'Preservation worker consumes exact qualified checkpoints and tail')
    return result

def verify(recovery,tail,boundary=lambda:None):
    checkpoint=verify_job(recovery,'checkpoint','checkpoint_reuse',recovery['checkpoint_reuse'],boundary)
    preservation=verify_job(recovery,'preservation','preservation_checkpoint',recovery['preservation'],boundary)
    executed=bound(recovery['tail_execution'],boundary);exits=bound(recovery['tail_workers_exit'],boundary)
    c.require(executed['status']=='passed' and executed['models_run']==executed['new_games_run']==0 and
        executed['combined']==recovery['tail_audit'] and executed['workers_exit']==recovery['tail_workers_exit'] and
        exits['status']=='passed' and exits['sources']==executed['sources'],'Passed exact four-lane wrapper execution')
    c.verify(executed['sources'],boundary)
    c.require(len(exits['workers'])==len(tail['lane_proofs'])==4,'Exactly four actual audit exits')
    for lane,(worker,item) in enumerate(zip(exits['workers'],tail['lane_proofs'],strict=True)):
        proof=bound(item,boundary)
        c.require(worker['lane']==lane and type(worker['exit_code']) is int and worker['exit_code']==0 and
            worker['exact_alive'] is False and worker['identity']==proof['identity'] and
            not c.exact_alive(worker['identity']),'Passed tail worker matches exact lane proof and actual exit')
    return dict(status='passed',checkpoint_identity=checkpoint['identity'],preservation_identity=preservation['identity'],
        tail_identities=[x['identity'] for x in exits['workers']],actual_exits_zero=True,models=0,games=0)
