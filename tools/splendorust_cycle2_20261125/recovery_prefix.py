"""Exact three passed owned phases; no trust in the failed outer completion."""
from . import common as c,execution_v4 as e


def phase(item,mode,inputs):
    receipt=e.read_bound(item);outer=e.validate_exit(receipt);request=e.read_bound(receipt['request'])
    c.require(request['component']=='collection' and request['mode']==mode and request['inputs']==inputs,
              'Passed prefix has exact actual component, mode and inputs')
    c.require(set(outer['payload'])=={'result'},'Exact unchanged inner result')
    value=e.read_bound(outer['payload']['result'])
    return dict(status='passed',execution=item,result=receipt['result'],payload=outer['payload']),value


def validate(item,implementation,release,root,collect_inputs):
    from tools.splendorust_cycle2_collection_20261125_v3 import audit,control
    prefix=e.read_bound(item)
    c.require(set(prefix)=={'schema','implementation_plan','release_item','cell_root','counterexamples','paused_collection','passed_tail_audit'},
              'Explicit frozen qualification recovery prefix')
    c.require(prefix['schema']=='cycle2_qualification_prefix_v1' and prefix['implementation_plan']==implementation
              and prefix['release_item']==release and prefix['cell_root']==str(root),'Exact unchanged paused qualification population')
    base=dict(plan_item=implementation)
    checks,checked=phase(prefix['counterexamples'],'qualification',base)
    c.require(checked['status']=='passed_actual_collector_counterexamples' and len(checked['comparisons'])==16,
              'All sixteen passed actual route comparisons are retained')
    first,paused=phase(prefix['paused_collection'],'collect',collect_inputs)
    c.require(paused['status']=='paused' and paused['all_cell_games_completed'] is False and paused['epoch']==0,
              'Only clean paused first epoch may continue; no interrupted decision retry')
    tail=e.read_bound(prefix['passed_tail_audit']);request=e.read_bound(tail['request'])
    expected={**base,'cell_root':str(root),'collect_execution':prefix['paused_collection'],
              'authority_snapshot':request['inputs']['authority_snapshot']}
    _,passed=phase(prefix['passed_tail_audit'],'audit',expected)
    c.require(passed['status']=='passed_saved_epoch' and passed['epoch']==0,
              'Existing semantic audit really passed independently')
    audit.reuse_guard(root,expected['authority_snapshot'])
    from tools.splendorust_future_pause_20261122.coordinator import Coordinator
    coord=Coordinator(root/'coordinator.sqlite');snapshot=coord.snapshot()
    c.require(snapshot['meta']['phase']=='PAUSED' and snapshot['meta']['epoch']==0
              and coord.read_checkpoint_seal(0) is None,'Exactly original unconsumed, unsealed pause')
    c.require(len(snapshot['lanes'])==4 and all(lane['next_ply']==1 and lane['active_token'] is None
              and not lane['terminal'] and lane['status']=='CHECKPOINTED' for lane in snapshot['lanes'].values()),
              'All four completed first moves remain; zero active decisions')
    return checks,first
