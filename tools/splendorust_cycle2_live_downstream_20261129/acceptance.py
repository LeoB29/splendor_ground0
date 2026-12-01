"""Same frozen sequential arithmetic and mandatory final complete byte integrity."""
from pathlib import Path
from . import common as c,closure


def analyze(plan,inputs,boundary,*,final):
    from .owner import verified_phase
    from tools.splendorust_cycle2_20261125 import sequential
    operational,_=verified_phase(inputs['operational_execution'],'block',plan)
    c.require(operational['stage']=='operational' and len(operational['games'])==8,'Eight operational games and exact full replays passed')
    c.require(1<=len(inputs['block_executions'])<=9,'Only planned complete400-game looks')
    pairs=[];blocks=[];last=None
    for index,item in enumerate(inputs['block_executions']):
        boundary();value,result=verified_phase(item,'block',plan)
        c.require(value['stage']=='main' and value['block']==index and len(value['games'])==400,'Exact ordered frozen prefix')
        c.require(last is None or last['stop'] is False,'No post-stop games can enter final analysis')
        c.require([p['pair_index'] for p in value['pairs']]==list(range(index*200,(index+1)*200)),'No removed or substituted pair')
        c.require([p['candidate'] for p in value['pairs']]==['cycle2_r0','cycle2_r1']*100,'Exact two predesignated candidate strata')
        pairs+=value['pairs'];blocks.append(result);last=sequential.analyze([p['score'] for p in pairs])
    value=dict(status='passed_final_live_science' if final else 'passed_live_look',blocks=blocks,game_count=400*len(blocks),
        pairs=pairs,sequential=last,reference='larger_r0',designated_candidate='cycle2_r0',automatic_promotion=False)
    if final:
        c.require(last['stop'] is True,'Final acceptance only after the unchanged stopping boundary')
        # Reconstruct the exhaustive physical closure from authenticated phase receipts;
        # a caller-supplied short inventory cannot waive any earlier evidence.
        physical=closure.final(plan,inputs['operational_execution'],inputs['block_executions'])
        from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch
        content=FreshContentEpoch(c.ROOT,boundary=boundary,external_inputs=[i for i in physical['artifacts'] if Path(i['path']).is_absolute()])
        value['raw_integrity']=content.verify_closure(physical['artifacts'],physical['path_sets'],physical['absences'])
        value['content_finished']=content.finish();value['verified_closure']=physical
        value['actual_owner_exit_still_required']=True
    return value
