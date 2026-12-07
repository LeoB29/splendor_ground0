"""Same frozen sequential arithmetic and mandatory final complete byte integrity."""
from pathlib import Path
from . import common as c,closure


def analyze(plan,inputs,boundary,*,final):
    from .owner import verified_phase
    from . import sequential,route  # cycle 3: the cycle-3 rebinding of the unchanged rule; block geometry
    geometry=route.of_plan(plan)
    operational,_=verified_phase(inputs['operational_execution'],'block',plan)
    c.require(operational['stage']=='operational' and len(operational['games'])==8,'Eight operational games and exact full replays passed')
    c.require(1<=len(inputs['block_executions'])<=geometry['blocks'],'Only planned complete400-game looks')
    pairs=[];blocks=[];last=None
    for index,item in enumerate(inputs['block_executions']):
        boundary();value,result=verified_phase(item,'block',plan)
        c.require(value['stage']=='main' and value['block']==index and len(value['games'])==geometry['games_per_block']
            and route.markers(plan)=={k:value[k] for k in route.MARKER_KEYS if k in value},'Exact ordered frozen prefix')
        c.require(last is None or last['stop'] is False,'No post-stop games can enter final analysis')
        c.require([p['pair_index'] for p in value['pairs']]==list(range(index*geometry['pairs_per_block'],(index+1)*geometry['pairs_per_block'])),'No removed or substituted pair')
        c.require([p['candidate'] for p in value['pairs']]==['cycle3_r0','cycle3_r1']*(geometry['pairs_per_block']//2),'Exact two predesignated candidate strata')
        pairs+=value['pairs'];blocks.append(result);last=(sequential.analyze([p['score'] for p in pairs]) if geometry['profile']=='scientific'
            else route.shakedown_look(pairs,index+1,geometry))
    value=dict(status=route.status(plan,final),blocks=blocks,game_count=geometry['games_per_block']*len(blocks),
        pairs=pairs,sequential=last,reference='cycle2_r0',designated_candidate='cycle3_r0',automatic_promotion=False,
        **route.markers(plan))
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
