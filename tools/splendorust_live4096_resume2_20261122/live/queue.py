"""One immutable block, atomic once-only claims and a strict failure barrier."""
from pathlib import Path
import os
from . import common as c,schedule
_NEXT={}

def prepare(folder,specs,*,stage,block,lanes):
    c.require(lanes in (1,4) and specs==schedule.stage_specs(stage,block),'Exact prospective block inventory')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    return c.save(folder/'queue.json',dict(schema='live4096_block_queue_v1',stage=stage,block=block,lanes=lanes,specs=specs))

def load(item):
    c.verify([item]);value=c.read(c.resolve(item))
    c.require(set(value)=={'schema','stage','block','lanes','specs'} and value['schema']=='live4096_block_queue_v1','Exact immutable block queue')
    c.require(value['lanes'] in (1,4) and value['specs']==schedule.stage_specs(value['stage'],value['block']),'Frozen complete block, no completion-order sampling')
    return value

def check_running(item):
    folder=c.resolve(item).parent
    c.require(not (folder/'abort.claim').exists() and not (folder/'abort.json').exists(),'A lane failed: no new decision dispatch')

def lease(item,lane):
    value=load(item);check_running(item);folder=c.resolve(item).parent/'leases';folder.mkdir(exist_ok=True)
    c.require(type(lane) is int and 0<=lane<value['lanes'],'Declared exact lane')
    key=(str(c.resolve(item)),lane)
    for offset in range(_NEXT.get(key,0),len(value['specs'])):
        spec=value['specs'][offset];_NEXT[key]=offset+1
        check_running(item);stem=f"g{spec['game_index']:04d}"
        # The empty lock is not a polled JSON document and is never reclaimed.
        try:handle=os.open(folder/(stem+'.claim'),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:continue
        os.close(handle)
        claim=c.save(folder/(stem+'.json'),dict(spec=spec,lane=lane,identity=c.identity(),queue=item,time=c.now()))
        check_running(item)
        return spec,claim
    return None

def fail(item,lane,error):
    folder=c.resolve(item).parent;lock=folder/'abort.claim'
    try:handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:return None
    os.close(handle)
    return c.save(folder/'abort.json',dict(lane=lane,error=error,identity=c.identity(),no_retry=True,time=c.now()))

def verify(item,lanes):
    value=load(item);check_running(item);folder=c.resolve(item).parent
    c.require(len(lanes)==value['lanes'] and {r['lane'] for r in lanes}==set(range(value['lanes'])),'Every frozen lane exited and reported')
    expected={s['game_index']:s for s in value['specs']};seen={}
    for lane in lanes:
        for row in lane['games']:
            claim=row['lease'];c.verify([claim]);data=c.read(c.resolve(claim));index=data['spec']['game_index']
            c.require(data['queue']==item and data['identity']==lane['identity'] and data['lane']==lane['lane'],'Exact birth identity owns once-only claim')
            c.require(index in expected and index not in seen and data['spec']==expected[index] and row['spec']==expected[index],'No missing, extra or duplicate game')
            c.require(c.resolve(claim)==folder/'leases'/f'g{index:04d}.json','Canonical claim custody')
            seen[index]=row
    c.require(set(seen)==set(expected),'Entire block complete before any look or following block')
    c.require({p.name for p in (folder/'leases').iterdir()}=={f'g{i:04d}.{suffix}' for i in expected for suffix in ('json','claim')},'No unfinished, duplicate or extra claim')
    return [seen[s['game_index']] for s in value['specs']]
