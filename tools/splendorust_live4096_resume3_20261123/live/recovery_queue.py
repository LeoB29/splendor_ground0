"""Single-use third recovery: four pinned continuations, then54 fresh games."""
from pathlib import Path
import os
from . import common as c,schedule

BLOCK=3
PRESERVED_GAMES=342
FRESH_START=1546
PINNED={0:1542,1:1545,2:1544,3:1543}
_PINNED_LEASED=set()
_NEXT={}


def expected_specs():return schedule.stage_specs('main',BLOCK)[PRESERVED_GAMES:400]


def prepare(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    return c.save(folder/'queue.json',dict(schema='live4096_recovery_queue_v3',stage='main',block=BLOCK,
        lanes=4,specs=expected_specs(),pinned={str(k):v for k,v in PINNED.items()},fresh_start=FRESH_START))


def load(item):
    c.verify([item]);value=c.read(c.resolve(item))
    c.require(value==dict(schema='live4096_recovery_queue_v3',stage='main',block=BLOCK,lanes=4,
        specs=expected_specs(),pinned={str(k):v for k,v in PINNED.items()},fresh_start=FRESH_START),
        'Exact58-game recovery queue with four prospectively pinned continuations')
    return value


def check_running(item):
    from .queue import check_running as ordinary
    ordinary(item)


def _claim(item,spec,lane,kind):
    check_running(item);folder=c.resolve(item).parent/'leases';folder.mkdir(exist_ok=True)
    stem=f"g{spec['game_index']:04d}";handle=os.open(folder/(stem+'.claim'),os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(handle)
    receipt=c.save(folder/(stem+'.json'),dict(spec=spec,lane=lane,kind=kind,identity=c.identity(),queue=item,time=c.now()))
    check_running(item);return spec,receipt


def lease(item,lane):
    value=load(item);c.require(type(lane) is int and lane in PINNED,'Exact recovery lane')
    key=(str(c.resolve(item)),lane);check_running(item)
    if key not in _PINNED_LEASED:
        spec=next(s for s in value['specs'] if s['game_index']==PINNED[lane])
        try:answer=_claim(item,spec,lane,'continued')
        except FileExistsError as exc:raise ValueError('Recovery continuation claim already consumed; never reclaim or retry') from exc
        _PINNED_LEASED.add(key);return answer
    fresh=[s for s in value['specs'] if s['game_index']>=FRESH_START]
    for offset in range(_NEXT.get(key,0),len(fresh)):
        _NEXT[key]=offset+1
        try:return _claim(item,fresh[offset],lane,'fresh')
        except FileExistsError:continue
    return None


def fail(item,lane,error):
    from .queue import fail as ordinary
    return ordinary(item,lane,error)


def verify(item,lanes):
    value=load(item);check_running(item);folder=c.resolve(item).parent
    c.require(len(lanes)==4 and {r['lane'] for r in lanes}==set(PINNED),'All four actual recovery lane reports')
    expected={s['game_index']:s for s in value['specs']};seen={}
    for lane in lanes:
        number=lane['lane'];rows=lane['games']
        c.require(rows and rows[0]['spec']['game_index']==PINNED[number],'Every lane first completes its own original interrupted game')
        for offset,row in enumerate(rows):
            c.verify([row['lease']]);claim=c.read(c.resolve(row['lease']));index=row['spec']['game_index']
            c.require(index in expected and index not in seen and row['spec']==claim['spec']==expected[index],
                'Every exact scheduled recovery game completed once')
            c.require(claim['queue']==item and claim['identity']==lane['identity'] and claim['lane']==number,
                'Original immutable recovery claim belongs to exact new lane owner')
            c.require(claim['kind']==('continued' if offset==0 else 'fresh') and
                (index==PINNED[number] if offset==0 else index>=FRESH_START),'Only four pinned games are continuations')
            c.require(c.resolve(row['lease'])==folder/'leases'/f'g{index:04d}.json','Canonical single-use recovery lease')
            seen[index]=row
    c.require(set(seen)==set(expected),'All58 continuation/fresh endings before the1600-game look')
    c.require({p.name for p in (folder/'leases').iterdir()}==
        {f'g{i:04d}.{suffix}' for i in expected for suffix in ('json','claim')},'No extra, duplicate or unfinished recovery claim')
    return [seen[s['game_index']] for s in value['specs']]
