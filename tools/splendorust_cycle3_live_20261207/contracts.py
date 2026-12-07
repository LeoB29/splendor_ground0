"""Pure, deterministic prospective live contracts; no approval or execution."""
from pathlib import Path
from . import common as c,provenance,route


def live_contract(implementation_item,expanded_inventory,*,purpose='scientific'):
    plan=c.read_bound(implementation_item)
    c.require(purpose in ('qualification','scientific','shakedown'),'Explicit prospective contract purpose')
    c.require(set(expanded_inventory)=={'sources','runtime_inputs','runtime_rebindings'},'Exact complete source/runtime inventory')
    expected=provenance.merge(plan['source_inputs'])
    c.require(expanded_inventory['sources']==[item for item in expected if not Path(item['path']).is_absolute()]
        and expanded_inventory['runtime_inputs']==[item for item in expected if Path(item['path']).is_absolute()],
        'Every generated endpoint/provenance/profile belongs to the exact reviewed closure')
    c.require(plan['qualification_only'] is (purpose=='qualification'),'Excluded clone contract or real committed endpoints')
    c.require(('shakedown' in plan)==(purpose=='shakedown'),'Cycle 3: shakedown contract if and only if a shakedown plan')
    controller=plan['placement']['controller_cpus'];audit=plan['placement']['audit_cpus']
    def mode(name,model,seconds,cpus):return dict(component='live',mode=name,model=model,seconds=float(seconds),cpus=cpus)
    modes=[mode('qualification',True,5*3600,controller),mode('qualification_audit',False,6*3600,audit)]
    if purpose in ('scientific','shakedown'):
        modes += [mode('play',True,168*3600,controller),mode('audit',False,168*3600,audit),
            mode('replay',True,168*3600,audit),mode('block',False,168*3600,audit),
            mode('look',False,168*3600,audit),mode('acceptance',False,48*3600,audit)]
    return dict(schema='cycle2_stage_freeze_v1',purpose=purpose,plan=plan['global_plan'],implementation_plan=implementation_item,
        **expanded_inventory,allowed_modes=modes,cacheable_modes=[] if purpose=='qualification' else ['audit','block'],
        driver_operations=[dict(qualification='live_qualification',scientific='live',shakedown='live_shakedown')[purpose]],controller_cpus=controller,
        original_clocks_required=True,stage_seconds=dict(qualification=6*3600,scientific=168*3600,shakedown=route.SHAKEDOWN_SECONDS)[purpose],
        observed_exit_required=True,automatic_retries=0)
