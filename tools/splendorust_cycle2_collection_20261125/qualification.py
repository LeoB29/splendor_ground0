"""Actual capture versus accepted r0 research and actual corrected target loader."""
from copy import deepcopy
from . import common as c,collector,data,replay
from .service import Service,identity

def compare_capture_reference(row,reference):
    c.require(row['action']==reference['action'], 'Capture and accepted r0 choose the same complete action')
    capture_trace=deepcopy(row['trace']);research_trace=deepcopy(reference['diagnostics'])
    capture_trace.pop('profile_id');research_trace.pop('profile_id')
    c.require(capture_trace==research_trace, 'Every common search phase and callback bit exactly agrees')
    capture=row['training_capture']
    if capture['eligible']:
        native=capture['native_capture'];telemetry=reference['research'][0]['telemetry']
        c.require(native['visits67']==telemetry['visits'] and native['q67']==telemetry['q'] and
            native['root_value']==telemetry['root_value'] and native['network_value']==telemetry['network_value'],
            'Original full root visits/Q exactly agree with accepted research')
    return dict(status='passed',eligible=capture['eligible'],exact_action_callbacks_visits_q=True)

def run(plan,folder,release,boundary,runtime_sources):
    cases=c.read_artifact(plan['qualification_cases']);rows=[];comparisons=[];services=[]
    try:
        for backend in ('r0_capture','r0_reference'):
            services.append(Service(folder/backend,backend,options=c.service_options(plan,plan['cpus'][len(services)]),
                model_deadline_utc=release['model_unix_deadline'],total_deadline_utc=release['unix_deadline']))
        for index,case in enumerate(cases['cases']+[cases['private_variant']]):
            boundary();before=case['snapshot'];spec=dict(game_id=f'qualification_{index:03d}',game_index=index,
                split='engineering',purpose='engineering_qualification_only')
            request=replay.token(before,spec,0,release,dict(identity=identity(),purpose='actual_loader_counterexample'))
            row=collector.decision(services[0],request,before,spec,0,plan['teacher'])
            source=c.save(folder/'moves'/f'{index:03d}.json',row);rows.append(row)
            request=replay.token(before,spec,0,release,dict(identity=identity(),purpose='accepted_r0_route_comparison'))
            result,clock=services[1].call(request,before)
            comparison=compare_capture_reference(row,result)
            comparisons.append(dict(case_id=case.get('id','private_hidden_repeat'),source=source,
                reference=c.save(folder/'references'/f'{index:03d}.json',dict(result=result,clock=clock,dispatch=request)),proof=comparison))
        checked=data.accepted.qualify_captured_rows(cases,rows,boundary=boundary)
        cleanups=[service.close() for service in services];services=[]
        return dict(status='passed_actual_collector_counterexamples',runtime_sources=runtime_sources,loader=checked,
            comparisons=comparisons,actual_service_cleanups=cleanups,training_updates=0,scientific_games=0,
            remaining='Four excluded natural engineering games, selected replays, actual pause/resume and independent audit still required')
    finally:
        for service in services:service.abort()
