"""Exhaustive physical read sets for independently committed saved-only phases."""
from pathlib import Path
import os
from . import common as c,audit,provenance


class Inventory:
    def __init__(self,external_inputs=()):
        from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch
        self.artifacts={};self.sets={};self.absences=set();self.executions=set()
        self.runtime=FreshContentEpoch(c.ROOT,external_inputs=c.runtime_allowlist(external_inputs),max_cache_bytes=0)
    def add(self,item):
        if Path(item['path']).is_absolute():self.runtime._path(item)
        else:c.resolve(item)
        c.require(self.artifacts.setdefault(item['path'],item)==item,'One exact physical byte identity')
    def file(self,path):self.add(c.artifact(path))
    def folder(self,path):
        path=c.safe_path(path);key=path.relative_to(c.ROOT).as_posix();names=[]
        if not path.exists():self.absences.add(key);return
        for parent,dirs,files in os.walk(path,followlinks=False):
            for name in dirs+files:c.safe_path(Path(parent)/name)
            for name in sorted(files):
                child=Path(parent)/name
                c.require('.pending' not in child.name,'No incomplete evidence publication')
                self.file(child);names.append(child.relative_to(path).as_posix())
        value=dict(root=key,paths=sorted(names))
        c.require(self.sets.setdefault(key,value)==value,'Exact closed file inventory')
    def execution(self,item):
        if item['path'] in self.executions:return
        self.executions.add(item['path']);self.add(item);value=c.read_bound(item)
        self.add(value['request']);self.add(value['result']);request=c.read_bound(value['request'])
        self.add(request['plan'])
        for key in ('clock','boot_identity'):self.add(request['release'][key])
        if request.get('semantic_spec') is not None:self.add(request['semantic_spec'])
        stage=c.read_bound(request['stage']);self.add(request['stage']);self.add(stage['independent_review'])
        self.add(stage['implementation_plan'])
        for source in stage['sources']+stage.get('runtime_inputs',[]):self.add(source)
        if stage.get('independent_review_execution') is not None:
            self.execution(stage['independent_review_execution'])
            review=c.read_bound(stage['independent_review'])
            c.require(type(review['checked_input_items']) is list and bool(review['checked_input_items']),
                'Qualified approval retains its complete checked immutable input closure')
            for checked in review['checked_input_items']:self.add(checked)
        if request['component']=='binding_review':self.add(request['inputs']['contract'])
        outer=c.read_bound(value['result']);self.add(outer['payload']['result'])
        self.folder(c.resolve(value['request']).parent)
        for key,value in request['inputs'].items():
            if key.endswith('_execution') and value is not None:self.execution(value)
            elif key.endswith('_executions'):
                for entry in value:self.execution(entry)
    def value(self):
        return dict(artifacts=sorted(self.artifacts.values(),key=lambda x:x['path']),
            path_sets=[self.sets[k] for k in sorted(self.sets)],absences=sorted(self.absences))


def cell(root,plan,inputs):
    root=c.safe_path(root);inv=Inventory(plan['worker_inputs']);config=c.read(root/'config.json')
    for item in provenance.validate_plan(plan):inv.add(item)
    snapshot=audit.closed_snapshot(root);saved=audit.SavedCoordinator(snapshot);epoch=saved.meta_snapshot()['epoch']
    inv.add(snapshot);inv.file(root/'config.json');inv.file(root/'ready.json');inv.add(config['release']);inv.add(inputs['plan_item'])
    inv.folder(root/'games')
    for index in range(epoch+1):
        base=root/f'epoch_{index:04d}'
        for lane in range(4):
            inv.folder(base/f'lane_{lane}');inv.absences.add((base/f'lane_{lane}/failure.json').relative_to(c.ROOT).as_posix())
        for name in ('owner.json','execution.json','checkpoint.json','coordinator_snapshot.json'):inv.file(base/name)
        inv.absences.add((base/'failure.json').relative_to(c.ROOT).as_posix())
        if index<epoch:
            capsule=c.read(root/f'epoch_{index:04d}/capsule.json');inv.file(root/f'epoch_{index:04d}/capsule.json')
            inv.file(root/f'handoff_{index+1:04d}.json');inv.add(capsule['audit']);inv.execution(capsule['audit_actual_exit'])
    for source in plan['worker_inputs']+[plan['global_plan'],plan['schedule'],plan['qualification_plan'],plan['graph_parity_plan'],
        plan['execution_authority'],plan['console_executable'],*plan['model_manifests'].values(),*plan['reference_goldens'].values()]:inv.add(source)
    for name in ('research_profiles','control_profiles'):
        for mapping in plan[name].values():
            for item in mapping.values():
                inv.add(item);profile=c.read_bound(item)
                for descriptor in profile['artifacts']:inv.add(descriptor)
    for key,value in inputs.items():
        if key.endswith('_execution') and value is not None:inv.execution(value)
    return dict(inv.value(),authority_snapshot=snapshot)


def final(plan,operational_execution,block_executions):
    """Derive final closure from actual accepted block inputs, not caller inventories."""
    from .owner import verified_phase
    inv=Inventory(plan['worker_inputs'])
    for item in [operational_execution,*block_executions]:
        proof,_=verified_phase(item,'block',plan);inv.execution(item)
        execution=c.read_bound(item);request=c.read_bound(execution['request']);inputs=request['inputs']
        root=c.safe_path(inputs['cell_root']);part=cell(root,plan,inputs)
        for artifact in part['artifacts']:inv.add(artifact)
        for path_set in part['path_sets']:
            c.require(inv.sets.setdefault(path_set['root'],path_set)==path_set,'Stable final cell inventory')
        inv.absences.update(part['absences'])
        c.require(proof['plan']==inputs['plan_item'],'Accepted exact block implementation')
    return dict(inv.value(),operational_execution=operational_execution,block_executions=block_executions)
