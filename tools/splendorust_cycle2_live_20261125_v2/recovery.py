"""Separately owned saved-evidence recovery of excluded clone03 qualification.

No native child, network inference, game, retry, compaction or old-tree write is
performed here. The failed original execution remains failed. Both raw retained
streams and the corrected prospective logical codec are independently checked.
"""
from copy import deepcopy
from pathlib import Path
import time
from . import common as c,qualification,shared_records,compression,closure,provenance
from . import recovery_bridge,recovery_service,runtime_bridge

SCHEMA='cycle2_recovered_live_qualification_v1'
ORIGIN_KEYS=('original_driver_request','original_driver_exit','original_observer_result',
    'original_phase_exit','original_service_exit','original_phase_clock')
RESULT_KEYS={'schema','status','qualification_only','original_attempt_status','original_inputs','original_plan',
    'corrected_implementation','original_release','qualification','service_proof','codec_reconstruction',
    'reconstructed_manifest','requests','complete_decisions','graph_fixtures','model_calls','new_games','retries',
    'checked_input_items','evidence_path_sets','evidence_absences','source_bridge'}


def bounded_origin_boundary(phase,boundary):
    c.require(phase['operation']=='live_qualification' and phase['seconds']==21600,
        'Original six-hour qualification allowance is retained')
    def checked():
        boundary()
        c.require(phase['unix_start']<=time.time()<phase['unix_start']+phase['seconds'] and
            phase['monotonic_start']<=time.monotonic()<phase['monotonic_start']+phase['seconds'],
            'Saved recovery remains within original qualification clock; no reset')
    return checked


def assert_runtime_equivalence(old,new):
    """Exact weights/scientific settings; only reviewed sources/derived paths differ."""
    for key in ('cpus','placement','topology'):
        c.require(old[key]==new[key],'Exact original CPU placement and topology')
    science=c.read_bound(old['global_plan'])
    for key,value in science.items():
        if key=='source_inputs':
            c.require(all(item in old[key] and item in new[key] for item in value),'Original scientific source obligations retained')
        else:c.require(old[key]==new[key]==value,'Every original frozen scientific field remains unchanged: '+key)
    c.require(old['qualification_only'] is True and new['qualification_only'] is True and
        old['global_plan']==new['global_plan'] and old['model_weights']==new['model_weights'] and
        old['schedule']==new['schedule'] and old['graph_parity_plan']==new['graph_parity_plan'] and
        old['reference_goldens']==new['reference_goldens'] and
        c.read_bound(old['qualification_plan'])==c.read_bound(new['qualification_plan']),
        'Same excluded clone weights, original science, exact fixtures and saved-reference decisions')
    for model in c.MODEL_IDS:
        a=c.read_bound(old['model_manifests'][model]);b=c.read_bound(new['model_manifests'][model])
        c.require(a['checkpoint']['sha256']==b['checkpoint']['sha256'] and
            a['checkpoint']['bytes']==b['checkpoint']['bytes'] and a['metadata']==b['metadata'],
            'Byte-identical state-only model and training metadata')
        for kind in ('research_profiles','control_profiles'):
            c.require(set(old[kind][model])==set(new[kind][model]),'Same finite profile set')
            for key in old[kind][model]:
                left=c.read_bound(old[kind][model][key]);right=c.read_bound(new[kind][model][key])
                for document,exported,manifest_item in ((left,a,old['model_manifests'][model]),(right,b,new['model_manifests'][model])):
                    c.require(document['derived_manifest']==manifest_item and document['state_only_checkpoint']==exported['checkpoint'] and
                        document['checkpoint']==exported['checkpoint']['path'] and document['checkpoint_sha256']==exported['checkpoint']['sha256'],
                        'Every rewritten profile path binds its identical exported tensor state')
                    allowed=[manifest_item,exported['checkpoint'],exported['tensor_manifest']]
                    document['artifacts']=[item for item in document['artifacts'] if item not in allowed]
                    for label in ('derived_manifest','state_only_checkpoint','checkpoint'):document.pop(label)
                c.require(left==right,'No prospective search/rule/precision/profile setting changes')


def reconstruct_retained(exit,folder,boundary):
    recovery_service.validate_compaction_failure(exit,folder)
    summary_item=c.artifact(folder/'service/forensic_summary.json');summary=c.read_bound(summary_item)
    forensic=summary['artifact'];originals=[exit['wire'],forensic]
    c.verify(originals,boundary)
    compression.verify(exit['wire'],exit['wire_archive'],boundary)
    manifest=dict(schema=shared_records.SCHEMA,storage='physical_shared_record_manifest',
        service_folder=(folder/'service').relative_to(c.ROOT).as_posix(),initialization=exit['initialization'],
        links=deepcopy(exit['requests']),service_exit=c.artifact(folder/'service/service_exit.json'),
        forensic_summary=summary_item,logical_wire=shared_records._logical(exit['wire']),
        logical_wire_archive=dict(original=shared_records._logical(exit['wire_archive']['original']),
            compressed=shared_records._logical(exit['wire']),lossless=True),
        logical_forensic=shared_records._logical(forensic),proof=None,requests=len(exit['requests']),
        forensic_events=summary['events'],forensic_terminal_sha256=summary['terminal_sha256'],
        wire_line_ending='CRLF',forensic_line_ending='LF',codec_parameters=shared_records.codec_parameters())
    manifest['proof']=shared_records._reconstruct(manifest,boundary)
    shared_records._verify_retained(manifest,boundary);c.verify(originals,boundary)
    return manifest


def evidence(origin,plan,inputs):
    old=origin['original_plan'];inv=closure.Inventory([*old['worker_inputs'],*plan['worker_inputs']])
    for item in [*origin['checked_input_items'],*old['worker_inputs'],*plan['worker_inputs'],
        inputs['plan_item'],*provenance.validate_plan(old),*provenance.validate_plan(plan)]:inv.add(item)
    # This is the finite 31-request engineering lifetime, never a study archive.
    root=c.resolve(inputs['original_service_exit']).parent
    inv.folder(root)
    for name in ('shared_records.json','transport/stdout.log','service/failure.json','service/decision_timeout.json'):
        path=root/name;c.require(not path.exists(),'Preserved absent failed-compaction/decision artifacts')
        inv.absences.add(path.relative_to(c.ROOT).as_posix())
    return inv.value()


def run(plan,inputs,folder,boundary,runtime_sources,release):
    from . import recovery_origin
    c.require(set(inputs)==set(ORIGIN_KEYS)|{'plan_item'},'Exact saved recovery input contract')
    origin_inputs={k:inputs[k] for k in ORIGIN_KEYS};recovery_origin.bind_inputs(origin_inputs)
    guard=bounded_origin_boundary(c.read_bound(inputs['original_phase_clock']),boundary);guard()
    c.require(c.read_bound(inputs['plan_item'])==plan and runtime_sources==plan['corrected_source_receipt'],
        'Exact corrected implementation and once-only actual runtime guard')
    c.validate_plan(plan,qualification=True)
    origin=recovery_origin.validate_origin(origin_inputs,guard)
    c.require(release==origin['original_release'],'No new original cycle release')
    old=origin['original_plan'];assert_runtime_equivalence(old,plan)
    c.verify_worker_inputs(old,guard);c.verify_worker_inputs(plan,guard)
    before=evidence(origin,plan,inputs)
    original_exit=c.read_bound(inputs['original_service_exit']);life=c.resolve(inputs['original_service_exit']).parent
    bridge=dict(runtime=runtime_bridge.verify(),service=recovery_bridge.verify())
    service=recovery_service.verify_retained_services([inputs['original_service_exit']],old,guard)
    rows=[]
    for descriptor in original_exit['requests'][1:]:
        guard();link=c.read_bound(descriptor);request=c.read_bound(link['input'])
        rows.append(dict(payload=request['payload'],source=link['source']))
    qualified=qualification.verify_live_qualification(rows,old,service_folder=life/'service',boundary=guard)
    manifest=reconstruct_retained(original_exit,life,guard)
    after=evidence(origin,plan,inputs);c.require(before==after,'Complete finite physical evidence closure unchanged through recovery')
    guard();folder=c.safe_path(folder,output=True);folder.mkdir(parents=True,exist_ok=False)
    reconstructed=c.save(folder/'reconstructed_manifest.json',dict(schema='cycle2_saved_codec_reconstruction_v1',
        original_service_exit=inputs['original_service_exit'],manifest=manifest,old_tree_unchanged=True,
        physical_manifest_not_published_in_original_life=True,model_calls=0,new_games=0,retries=0))
    value=dict(schema=SCHEMA,status='passed_recovered_saved_qualification',qualification_only=True,
        original_attempt_status='failed_preserved',original_inputs=origin_inputs,
        original_plan=origin['original_plan_item'],corrected_implementation=inputs['plan_item'],original_release=release,
        qualification=qualified,service_proof=service,codec_reconstruction=manifest['proof'],reconstructed_manifest=reconstructed,
        requests=31,complete_decisions=183,graph_fixtures=33,model_calls=0,new_games=0,retries=0,
        checked_input_items=sorted([*after['artifacts'],reconstructed],key=lambda x:x['path']),
        evidence_path_sets=after['path_sets'],evidence_absences=after['absences'],source_bridge=bridge)
    guard();return dict(result=c.save(folder/'component_result.json',value))


def validate_evidence_closure(value,origin):
    """Fresh integrity includes added/removed files and forbidden new failures."""
    root=c.resolve(value['original_inputs']['original_service_exit']).parent
    allowed=c.read_bound(value['corrected_implementation'])['worker_inputs']+origin['original_plan']['worker_inputs']
    inv=closure.Inventory(allowed);inv.folder(root)
    c.require(value['evidence_path_sets']==inv.value()['path_sets'],'Exact closed service path inventory remains unchanged')
    absent=sorted((root/name).relative_to(c.ROOT).as_posix() for name in
        ('shared_records.json','transport/stdout.log','service/failure.json','service/decision_timeout.json'))
    c.require(value['evidence_absences']==absent and all(not c.safe_path(c.ROOT/name).exists() for name in absent),
        'No new compaction, raw-log substitution, service failure or deadline failure')
    items=value['checked_input_items']
    c.require(len({x['path'] for x in items})==len(items) and
        all(item in items for item in inv.value()['artifacts']), 'Every retained file belongs to the complete checked byte closure')
    c.verify(items,external_inputs=allowed)


def validate_result(item,expected_original_inputs=None,*,actual_exit):
    """Historical validation binds observed exits to the original admission cap."""
    from . import recovery_origin
    from . import execution
    receipt=c.read_bound(actual_exit);outer=execution.validate_exit(receipt);request=c.read_bound(receipt['request'])
    c.require(request['component']=='live' and request['mode']=='qualification_recovery' and request['model'] is False and
        outer['payload']==dict(result=item),'Exact separately owned saved-only recovery result')
    value=c.read_bound(item)
    c.require(set(value)==RESULT_KEYS and value['schema']==SCHEMA and value['status']=='passed_recovered_saved_qualification' and
        value['qualification_only'] is True and value['original_attempt_status']=='failed_preserved',
        'Explicit recovered qualification; original failed attempt never relabelled')
    c.require(all(type(value[k]) is int and value[k]==n for k,n in
        [('requests',31),('complete_decisions',183),('graph_fixtures',33),('model_calls',0),('new_games',0),('retries',0)]),
        'Complete fixed excluded qualification and no new scientific computation')
    if expected_original_inputs is not None:c.require(value['original_inputs']==expected_original_inputs,'Exact frozen failed provenance')
    origin=recovery_origin.validate_origin(value['original_inputs'],lambda:None)
    c.require(value['original_plan']==origin['original_plan_item'] and value['original_release']==origin['original_release'],
        'Recovered proof retains original source plan and deadlines')
    c.require(request['inputs']==dict(value['original_inputs'],plan_item=value['corrected_implementation']) and
        request['release']==value['original_release'],'Actual recovery binds exact original evidence and corrected runtime')
    phase=c.read_bound(value['original_inputs']['original_phase_clock'])
    for clock in ('unix','monotonic'):
        c.require(phase[clock+'_start']<=receipt[clock+'_start']<=receipt[clock+'_end']<phase[clock+'_start']+phase['seconds'],
            'Actual saved recovery completed within original six-hour qualification clock')
    qualified=value['qualification'];service=value['service_proof']
    c.require(qualified['status']=='passed' and qualified['complete_decisions']==183 and qualified['graph_fixtures']==33 and
        qualified['qualification_requests']==30 and qualified['no_models_executed_by_saved_verifier'] is True and
        len(service)==1 and service[0]['actual_exit']==value['original_inputs']['original_service_exit'] and
        service[0]['status']=='passed_saved_service_recovery' and service[0]['requests']==31 and
        service[0]['partial_unaccepted_wire_tail'] is None,'Complete independently reconstructed qualification/service proof')
    reconstructed=c.read_bound(value['reconstructed_manifest'])
    c.require(reconstructed['schema']=='cycle2_saved_codec_reconstruction_v1' and reconstructed['old_tree_unchanged'] is True and
        reconstructed['physical_manifest_not_published_in_original_life'] is True and
        reconstructed['original_service_exit']==value['original_inputs']['original_service_exit'] and
        reconstructed['manifest']['proof']==value['codec_reconstruction'] and
        value['codec_reconstruction']['both_original_gzip_byte_streams_exact'] is True,
        'Separate exact codec proof, never a substituted original physical manifest')
    c.require(type(value['checked_input_items']) is list and bool(value['checked_input_items']) and
        all(item in value['checked_input_items'] for item in [*origin['checked_input_items'],value['reconstructed_manifest']]),
        'Complete original authority closure retained for fresh downstream integrity checks')
    validate_evidence_closure(value,origin)
    return value
