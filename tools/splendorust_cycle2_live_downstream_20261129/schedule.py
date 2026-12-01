"""Exact already-reserved paired setups; no redraw or result-dependent choice."""
from . import common as c
from tools.splendorust_cycle2_20261125 import reservation


def load(item,boundary=lambda:None):
    value=c.read_bound(item,boundary)
    c.require(value==dict(schema='cycle2_live_pairs_v1',domain=reservation.DOMAIN,pairs=reservation.live_pairs()),
        'Only the already-reserved original 1,800 main and four operational pairs')
    pairs=value['pairs'];c.require(len({p['seed_decimal'] for p in pairs})==1804,'All independently reserved setup seeds unique')
    return pairs


def expand(pair):
    c.require(pair in reservation.live_pairs(),'Exact reserved prospective pair')
    result=[]
    for seat,game_id in zip(pair['candidate_seats'],pair['game_ids'],strict=True):
        result.append(dict(stage=pair['stage'],block=pair['block'],game_id=game_id,
            game_index=pair['pair_index']*2+seat,pair_index=pair['pair_index'],candidate=pair['candidate'],
            candidate_seat=seat,reference='larger_r0',seed_decimal=pair['seed_decimal'],start_player=0,
            simulations=512,world_pool=3,internal_seconds=119.,complete_seconds=120.))
    return result


def block(item,index,boundary=lambda:None):
    c.require(type(index) is int and 0<=index<9,'Only the nine frozen 400-game looks')
    pairs=[p for p in load(item,boundary) if p['stage']=='main' and p['block']==index]
    c.require(len(pairs)==200 and all(sum(p['candidate']==candidate for p in pairs)==100 for candidate in c.MODEL_IDS[1:]),
        'Balanced fixed seed strata at every scheduled look')
    return [game for pair in pairs for game in expand(pair)]


def operational(item,boundary=lambda:None):
    return [game for pair in load(item,boundary) if pair['stage']=='operational' for game in expand(pair)]


def initial(spec):
    from tools.future_training_rules_20261021 import decode_training_snapshot
    from tools.external_strength_screen_20261018 import rules
    c.require(spec in expand(next(p for p in reservation.live_pairs() if p['stage']==spec['stage']
        and p['pair_index']==spec['pair_index'])),'Exact scheduled game before initial-state creation')
    state=rules.CorrectedEnv(seed=int(spec['seed_decimal'])).initial_state()
    state.current_player=state.start_player=spec['start_player']
    snapshot=rules.serialize_snapshot(state);decode_training_snapshot(snapshot);return snapshot


def validate_spec(spec):
    matches=[p for p in reservation.live_pairs() if p['stage']==spec['stage'] and p['pair_index']==spec['pair_index']]
    c.require(len(matches)==1 and spec in expand(matches[0]),'Exact already-reserved game, role and matched budget')
    return spec
