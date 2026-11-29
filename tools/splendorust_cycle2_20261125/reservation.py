"""One prospective setup registry for collection and later live evaluation."""
import hashlib
import time
from . import common as c
from tools.splendorust_cycle2_collection_20261125 import schedule as collection
from tools.splendorust_live4096_resume3_20261123.schedule import registered_files, scan_registered

DOMAIN = 'splendorust_cycle2_live_20261125_v1'


def live_pairs():
    result = []
    for stage, count in [('operational',4), ('main',1800)]:
        for index in range(count):
            candidate = 'cycle2_r'+str(index%2)
            seed = str(int.from_bytes(hashlib.sha256(f'{DOMAIN}|{stage}|{index}'.encode()).digest(),'big'))
            result.append(dict(stage=stage,pair_index=index,candidate=candidate,seed_decimal=seed,
                               game_ids=[f'{stage}_{index:04d}_s0',f'{stage}_{index:04d}_s1'],
                               candidate_seats=[0,1],reference='larger_r0',block=index//200 if stage=='main' else None))
    return result


def run():
    begun=time.monotonic();folder=c.PREP/'reservation01'
    c.require(not folder.exists(),'Unique preserved setup reservation')
    collection_specs=collection.build()['specifications']+collection.engineering()
    pairs=live_pairs()
    targets={int(x['seed_decimal']) for x in collection_specs+pairs}
    c.require(len(targets)==len(collection_specs)+len(pairs),'No cross-stage setup seed collision')
    def boundary():
        c.require(time.monotonic()-begun<3600,'One-hour complete seed registry scan bound')
    checked=[];collisions=[];excluded=[];fallbacks=[]
    excluded_roots=(c.OUT,c.PREP,c.ROOT/'outputs/splendorust_cycle2_collection_20261125_01',
                    c.ROOT/'outputs/splendorust_cycle2_training_20261125_01',
                    c.ROOT/'outputs/splendorust_cycle2_live_20261125_01')
    for name in registered_files(boundary):
        boundary();path=c.ROOT/name
        if any(path.is_relative_to(root) for root in excluded_roots):
            excluded.append(name);continue
        found,item,fallback=scan_registered(path,targets,boundary)
        checked.append(item)
        if found:collisions.append(name)
        if fallback:fallbacks.append(name)
    receipt=c.publish(folder/'seed_registry.json',dict(status='passed' if not collisions else 'failed',
        checked=checked,collisions=collisions,own_outputs_excluded=excluded,unicode_semantic_fallbacks=fallbacks,
        target_count=len(targets),elapsed_seconds=time.monotonic()-begun,skipped_oversized=[],
        scope='Every discovered registered manifest/schedule/seed_registry/reserved_panel/freeze/selection/reservation JSON; not unregistered raw logs',
        new_models=0,new_games=0))
    c.require(not collisions,'Seed collision preserved; never redraw')
    schedule=c.publish(folder/'live_pair_schedule.json',dict(schema='cycle2_live_pairs_v1',domain=DOMAIN,pairs=pairs))
    return c.publish(folder/'reservation.json',dict(status='reserved',seed_registry=receipt,live_pairs=schedule,
        collection_specifications_sha256=c.digest(collection_specs),new_models=0,new_games=0))


if __name__=='__main__':
    print(c.canonical(run()))
