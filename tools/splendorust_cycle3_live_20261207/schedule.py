"""Exact already-reserved paired setups; no redraw or result-dependent choice."""
from . import common as c
from . import route  # cycle 3: the R3 live reservation (science) or the bound shakedown pairs


def load(item,boundary=lambda:None):
    value=c.read_bound(item,boundary)
    geometry=route.of_domain(value.get('domain') if type(value) is dict else None)
    c.require(value==dict(schema='cycle2_live_pairs_v1',domain=geometry['domain'],pairs=route.live_pairs(geometry)),
        'Only the already-reserved original 1,800 main and four operational pairs (or the bound shakedown pairs)')
    pairs=value['pairs'];c.require(len({p['seed_decimal'] for p in pairs})==geometry['pair_count'],'All independently reserved setup seeds unique')
    return pairs


def expand(pair):
    c.require(pair in route.pairs_for(pair),'Exact reserved prospective pair')
    result=[]
    for seat,game_id in zip(pair['candidate_seats'],pair['game_ids'],strict=True):
        result.append(dict(stage=pair['stage'],block=pair['block'],game_id=game_id,
            game_index=pair['pair_index']*2+seat,pair_index=pair['pair_index'],candidate=pair['candidate'],
            candidate_seat=seat,reference='cycle2_r0',seed_decimal=pair['seed_decimal'],start_player=0,
            simulations=512,world_pool=3,internal_seconds=119.,complete_seconds=120.,**route.spec_marker(pair)))
    return result


def block(item,index,boundary=lambda:None):
    pairs=load(item,boundary);geometry=route.of_pairs(pairs)
    c.require(type(index) is int and 0<=index<geometry['blocks'],'Only the nine frozen 400-game looks (or the bound shakedown blocks)')
    pairs=[p for p in pairs if p['stage']=='main' and p['block']==index]
    c.require(len(pairs)==geometry['pairs_per_block'] and all(sum(p['candidate']==candidate for p in pairs)==geometry['pairs_per_block']//2 for candidate in c.MODEL_IDS[1:]),
        'Balanced fixed seed strata at every scheduled look')
    return [game for pair in pairs for game in expand(pair)]


def operational(item,boundary=lambda:None):
    return [game for pair in load(item,boundary) if pair['stage']=='operational' for game in expand(pair)]


def initial(spec):
    from tools.future_training_rules_20261021 import decode_training_snapshot
    from tools.external_strength_screen_20261018 import rules
    c.require(spec in expand(next(p for p in route.pairs_for(spec) if p['stage']==spec['stage']
        and p['pair_index']==spec['pair_index'])),'Exact scheduled game before initial-state creation')
    state=rules.CorrectedEnv(seed=int(spec['seed_decimal'])).initial_state()
    state.current_player=state.start_player=spec['start_player']
    snapshot=rules.serialize_snapshot(state);decode_training_snapshot(snapshot);return snapshot


def validate_spec(spec):
    matches=[p for p in route.pairs_for(spec) if p['stage']==spec['stage'] and p['pair_index']==spec['pair_index']]
    c.require(len(matches)==1 and spec in expand(matches[0]),'Exact already-reserved game, role and matched budget')
    return spec
