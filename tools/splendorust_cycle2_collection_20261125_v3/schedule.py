"""One new immutable seed domain: 4096 training and 256 sealed assessment."""
import hashlib
from . import common as c

DOMAIN='splendorust_cycle2_collection_20261125_v1'
COUNTS={'train':4096,'validation':128,'offline':128}

def specification(split,index,ordinal):
    c.require(split in (*COUNTS,'engineering') and type(index) is int and index>=0, 'Explicit split/index')
    seed=int.from_bytes(hashlib.sha256(f'{DOMAIN}|{split}|{index}'.encode()).digest()[:8],'big')
    return dict(game_id=f'{split}_{index:04d}',game_index=ordinal,split=split,seed_decimal=str(seed),
        start_player=index%2,teacher_simulations=512,world_pool=3,cpuct=.4,teacher_id=c.TEACHER,
        purpose='engineering_qualification_only' if split=='engineering' else 'fresh_corrected_cycle2_source')

def build():
    specs=[]
    for split,count in COUNTS.items():
        for index in range(count):specs.append(specification(split,index,len(specs)))
    c.require(len({s['seed_decimal'] for s in specs})==4352, 'No within-cycle seed collisions')
    return dict(schema='cycle2_schedule_v1',domain=DOMAIN,specifications=specs,
        cells=[dict(cell_id=f'c{i:03d}',specifications=specs[i*16:(i+1)*16]) for i in range(272)])

def engineering(): return [specification('engineering',i,4352+i) for i in range(4)]

def assert_disjoint(prior_seeds):
    current={s['seed_decimal'] for s in build()['specifications']+engineering()}
    c.require(not current.intersection(map(str,prior_seeds)), 'Fresh frozen seeds collide with prior inventories; no redraw')
    return dict(status='passed',fresh_games=4352,engineering_games=4,prior_seed_count=len(set(map(str,prior_seeds))))
