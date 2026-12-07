"""One isolated service, original120s per selected move, exact captured comparison."""
from copy import deepcopy
from pathlib import Path
import time
import uuid
import psutil
from . import common as c,data,collector,audit
from .service import Service

def token(before,spec,ply,release,owner):
    from tools.splendorust_future_pause_20261122.coordinator import boot_id
    mono,wall=time.monotonic(),time.time()
    c.require(wall<release['model_unix_deadline'], 'Original model cutoff before verification dispatch')
    return dict(token_id=uuid.uuid4().hex,game_id=spec['game_id'],ply=ply,before_sha256=c.digest(before),
        owner=owner,decision_seconds=120.,internal_seconds=119.,dispatch_monotonic=mono,dispatch_utc=wall,
        deadline_monotonic=min(mono+120.,mono+release['model_unix_deadline']-wall),
        deadline_utc=min(wall+120.,release['model_unix_deadline']),model_deadline_utc=release['model_unix_deadline'],
        total_deadline_utc=release['unix_deadline'],clock_domain=boot_id(),verification_only=True)

def validate_prefix(prior,selection,teacher,release):
    c.require(prior['status']=='paused_selected_replays' and prior['selection_sha256']==c.digest(selection) and
        prior['teacher']==teacher and prior['original_deadlines']==dict(model=release['model_unix_deadline'],total=release['unix_deadline']) and
        type(prior['next_index']) is int and prior['next_index']==len(prior['checks'])<len(selection),
        'Exact clean paused replay prefix under original limits')
    c.require([x['original'] for x in prior['checks']]==[x['original'] for x in selection[:prior['next_index']]],
        'Only the exact completed verification prefix may be reused')
    c.require(prior['all_actual_services_closed'] is True and prior['game_replacements']==0, 'Actual clean prior replay closure')
    return prior['next_index']

def run(root,plan,folder,release,boundary=lambda:None,*,full_games=False,pause_path=None,prior_replay=None,pause_after_replays=None):
    from .service import identity
    root=c.safe_path(root);folder=c.safe_path(folder,output=True)
    config=c.read(root/'config.json');execution=c.read(root/f'epoch_{__import__("tools.splendorust_cycle2_downstream_20261129.database",fromlist=["Coordinator"]).Coordinator(root/"coordinator.sqlite").meta_snapshot()["epoch"]:04d}'/'execution.json')
    c.require(type(full_games) is bool and (not full_games or config['engineering'] is True), 'Whole-game plumbing qualification remains excluded')
    c.require(execution['all_cell_games_completed'] is True, 'Replay barrier after all natural endings')
    from tools.splendorust_cycle2_downstream_20261129.database import Coordinator
    coord=Coordinator(root/'coordinator.sqlite')
    c.require(coord.meta_snapshot()['phase']=='PAUSED', 'No gameplay clients may overlap selected replays')
    for row in coord.snapshot()['lanes'].values():
        c.require(all(__import__('tools.splendorust_future_pause_20261122.service',fromlist=['absent']).absent(x) for x in row['cleanup']['receipt']['identities']), 'All four gameplay workers and services absent')
    c.require(pause_after_replays is None or config['engineering'] is True and type(pause_after_replays) is int and pause_after_replays>0,
        'Explicit excluded replay pause injection only')
    selection=[]
    for spec in config['specs']:
        document=c.read(root/'games'/spec['game_id']/'game.json')
        selection += [dict(spec=spec,original=item) for item in (document['rows'] if full_games else audit.selected_replays(document))]
    rows=[];segments=[];archive=[]
    if prior_replay is not None:
        validate_prefix(prior_replay,selection,plan['teacher'],release)
        c.require(prior_replay['cell']==config['cell_id'] and prior_replay['full_games'] is full_games, 'Exact replay scope')
        c.verify(prior_replay['archive'],boundary)
        rows=deepcopy(prior_replay['checks']);segments=deepcopy(prior_replay['segments']);archive=deepcopy(prior_replay['archive'])
    begin=len(rows);service=None;cleanup=None;paused=False;new_checks=[]
    def requested_pause():
        if pause_after_replays is not None and len(rows)-begin>=pause_after_replays:return True
        if pause_path is None:return False
        from tools.splendorust_future_pause_20261122.receipts import safe_path
        path=Path(pause_path)
        if path.is_absolute():path=path.relative_to(c.ROOT)
        return safe_path(c.ROOT,path.as_posix(),existing=False).exists()
    try:
        for entry in selection[begin:]:
                if requested_pause():paused=True;break
                spec,selected=entry['spec'],entry['original']
                if service is None:
                    service=Service(folder/'service',options=c.service_options(plan,plan['cpus'][1]),
                        model_deadline_utc=release['model_unix_deadline'],total_deadline_utc=release['unix_deadline'])
                if requested_pause():paused=True;break
                boundary();c.boundary(plan,release,model=True);original=c.read_artifact(selected)
                lane=(original['lane']+1)%4
                for ident in [service.identity,*service.ready['native']]:
                    process=psutil.Process(ident['pid']);c.require(process.create_time()==ident['created'], 'Exact replay service/native identity before pinning')
                    process.cpu_affinity([plan['cpus'][lane]])
                request=token(original['before'],spec,original['ply'],release,dict(identity=identity(),purpose='selected_exact_replay'))
                row=collector.decision(service,request,original['before'],spec,lane,plan['teacher'],replay_of=selected)
                item=c.save(folder/'replays'/f'{len(rows):04d}.json',row)
                check=audit.verify_replay(selected,item);rows.append(check);new_checks.append(check)
        if service is not None:
            cleanup=service.close();service=None
            segments.append(dict(service_folder=(folder/'service').relative_to(c.ROOT).as_posix(),checks=new_checks,cleanup=cleanup))
        archive += [c.artifact(path) for path in sorted(folder.rglob('*')) if path.is_file()]
        return dict(status='paused_selected_replays' if paused else 'passed_selected_replays',cell=config['cell_id'],checks=rows,actual_service_cleanup=cleanup,
            originals_preserved=True,other_clients_inactive=True,model_replay_count=len(rows),game_replacements=0,
            selection='all_engineering_moves' if full_games else 'three_ply_bands',selection_sha256=c.digest(selection),
            next_index=len(rows),full_games=full_games,teacher=plan['teacher'],segments=segments,archive=archive,
            all_actual_services_closed=True,original_deadlines=dict(model=release['model_unix_deadline'],total=release['unix_deadline']))
    finally:
        if service is not None:service.abort()
